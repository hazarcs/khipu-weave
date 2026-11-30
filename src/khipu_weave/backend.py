"""Configurable hosted/local LLM transport; credentials are read only at call time."""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field, replace
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ._protocols import OutputLimitError, build_request, read_response, resolve_format
from .rate_limit import RequestRateLimiter


class BackendError(RuntimeError):
    """Inference failed. Provider bodies and credentials are never included."""

    def __init__(self, message: str, *, status_code=None, reason_code=None, retry_after=None):
        super().__init__(message)
        self.status_code = status_code
        self.reason_code = reason_code
        self.retry_after = retry_after


def _retry_after_seconds(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            deadline = parsedate_to_datetime(value)
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            return max(0, deadline.timestamp() - time.time())
        except (ValueError, OverflowError, OSError):
            return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _reject_constant(value: str) -> None:
    raise ValueError("Nonfinite JSON number")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class ChatBackend:
    """Hosted/local HTTP backend with selectable API format and authentication.

    Use API_KEY_ENV to select an environment variable, never pass a key into
    estimator parameters. This keeps keys out of repr(), clones and pickles.
    """

    base_url: str
    model: str
    api_key_env: str = "LLM_API_KEY"
    timeout: float = 120
    max_retries: int = 2
    max_tokens: int = 4096
    temperature: Optional[float] = 0
    json_mode: bool = False
    requests_per_minute: int = 0
    api_format: str = "auto"
    auth_header: Optional[str] = None
    auth_scheme: Optional[str] = None
    token_parameter: str = "max_tokens"
    system_role: str = "system"
    api_version: str = "2026-10-21"
    extra_headers_env: str = ""
    request_log: list = field(default_factory=list, init=False, repr=False, compare=False)
    _rate_limiter: object = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def from_env(cls, dotenv_path: str = ".env") -> ChatBackend:
        """Explicitly load .env without overriding existing environment values."""
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=dotenv_path, override=False)
        base_url = os.getenv("LLM_BASE_URL", "").strip()
        model = os.getenv("LLM_MODEL", "").strip()
        if not base_url or not model:
            raise ValueError("Set LLM_BASE_URL and LLM_MODEL in the environment or .env")
        temperature = os.getenv("LLM_TEMPERATURE", "0").strip()
        try:
            return cls(
                base_url=base_url,
                model=model,
                api_key_env=os.getenv("LLM_API_KEY_ENV", "LLM_API_KEY"),
                timeout=float(os.getenv("LLM_TIMEOUT", "120")),
                max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
                max_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")),
                temperature=float(temperature) if temperature else None,
                json_mode=os.getenv("LLM_JSON_MODE", "false").lower() == "true",
                requests_per_minute=int(os.getenv("LLM_REQUESTS_PER_MINUTE", "15")),
                api_format=os.getenv("LLM_API_FORMAT", "auto").strip().lower(),
                auth_header=os.getenv("LLM_AUTH_HEADER"),
                auth_scheme=os.getenv("LLM_AUTH_SCHEME"),
                token_parameter=os.getenv("LLM_TOKEN_PARAMETER", "max_tokens").strip(),
                system_role=os.getenv("LLM_SYSTEM_ROLE", "system").strip(),
                api_version=os.getenv("LLM_API_VERSION", "2026-10-21").strip() or "2026-10-21",
                extra_headers_env=os.getenv("LLM_EXTRA_HEADERS_ENV", "LLM_EXTRA_HEADERS"),
            )
        except ValueError:
            raise ValueError("Invalid numeric LLM configuration") from None

    def complete(self, *, system: str, payload: dict) -> dict:
        """Return a parsed JSON object, retrying only transient transport errors."""
        parsed = urlparse(self.base_url)
        if (
            isinstance(self.requests_per_minute, bool)
            or not isinstance(self.requests_per_minute, int)
            or self.requests_per_minute < 0
        ):
            raise ValueError("requests_per_minute must be a nonnegative integer")
        if self.requests_per_minute and self._rate_limiter is None:
            object.__setattr__(self, "_rate_limiter", RequestRateLimiter(self.requests_per_minute))
        if (
            parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.scheme not in {"https", "http"}
            or not parsed.hostname
        ):
            raise ValueError("base_url must be an HTTP(S) URL without embedded credentials")
        if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Use HTTPS for remote endpoints; HTTP is allowed only on loopback")
        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
            or isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens <= 0
            or isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
            or not isinstance(self.model, str)
            or not self.model.strip()
        ):
            raise ValueError("Invalid backend settings")
        if self.temperature is not None and (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or not 0 <= self.temperature <= 2
        ):
            raise ValueError("temperature must be a finite number in [0, 2] or None")
        if self.system_role not in {"system", "developer", "user"}:
            raise ValueError("system_role must be system, developer or user")
        if self.token_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("token_parameter must be max_tokens or max_completion_tokens")
        api_format, base_url = resolve_format(self.api_format, self.base_url, self.model)
        if api_format == "anthropic" and not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}", self.api_version
        ):
            raise ValueError("api_version must be a date in YYYY-MM-DD format")
        key = os.getenv(self.api_key_env, "").strip()
        if not key and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise BackendError(f"Set {self.api_key_env} before calling the hosted API")
        url, body, protocol_headers = build_request(
            api_format,
            base_url,
            self.model,
            system,
            payload,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            json_mode=self.json_mode,
            system_role=self.system_role,
            token_parameter=self.token_parameter,
            api_version=self.api_version,
        )
        headers = self._headers(api_format, key, protocol_headers)
        request = Request(
            url,
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
        opener = build_opener(_NoRedirect)
        raw = None
        for attempt in range(self.max_retries + 1):
            waited = self._rate_limiter.wait() if self._rate_limiter is not None else 0.0
            entry = {
                "model": self.model,
                "api_format": api_format,
                "operation": payload.get("operation"),
                "attempt": attempt + 1,
                "status_code": None,
                "outcome": "started",
                "input_tokens": None,
                "output_tokens": None,
                "rate_limit_wait_seconds": round(waited, 3),
            }
            self.request_log.append(entry)
            try:
                with opener.open(request, timeout=self.timeout) as response:
                    raw = response.read()
                entry.update(status_code=200, outcome="received")
                break
            except HTTPError as exc:
                status = exc.code
                retry_after = (
                    _retry_after_seconds(exc.headers.get("Retry-After"))
                    if status == 429 and exc.headers is not None
                    else None
                )
                exc.close()
                entry.update(status_code=status, outcome="http_error")
                if attempt == self.max_retries or status not in {429, 500, 502, 503, 504}:
                    raise BackendError(
                        f"LLM request failed (HTTP {status})",
                        status_code=status,
                        retry_after=retry_after,
                    ) from None
            except (URLError, TimeoutError, OSError):
                entry["outcome"] = "connection_error"
                if attempt == self.max_retries:
                    raise BackendError("LLM request failed (connection or timeout)") from None
            time.sleep(min(2**attempt, 8))
        try:
            envelope = json.loads(raw, parse_constant=_reject_constant)
            content = read_response(api_format, envelope, entry)
            content = content.strip()
            if content.startswith("```json\n") and content.endswith("```"):
                content = content[8:-3]
            result = json.loads(content, parse_constant=_reject_constant)
            if not isinstance(result, dict):
                raise ValueError("Expected object")
            entry["outcome"] = "success"
            return result
        except OutputLimitError:
            entry["outcome"] = "output_limit"
            raise BackendError(
                "LLM response exceeded the output token limit", reason_code="output_limit"
            ) from None
        except (ValueError, TypeError, KeyError, IndexError, UnicodeError, AttributeError):
            entry["outcome"] = "invalid_output"
            raise BackendError(
                "LLM returned invalid, refused, or incomplete JSON output",
                reason_code="invalid_output",
            ) from None

    def _headers(self, api_format: str, key: str, protocol_headers: dict) -> dict:
        """Read optional headers at call time, keeping credentials out of estimator state."""
        header = self.auth_header or (
            "x-goog-api-key" if api_format == "gemini" else "Authorization"
        )
        scheme = self.auth_scheme
        if scheme is None:
            scheme = (
                "" if header.lower() in {"api-key", "x-api-key", "x-goog-api-key"} else "Bearer"
            )
        if not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", header):
            raise ValueError("Invalid authentication header name")
        if scheme and not re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", scheme):
            raise ValueError("Invalid authentication scheme")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **protocol_headers,
        }
        if key:
            headers[header] = (scheme + " " if scheme else "") + key
        if self.extra_headers_env:
            try:
                extra = json.loads(
                    os.getenv(self.extra_headers_env, "{}"), parse_constant=_reject_constant
                )
                if not isinstance(extra, dict):
                    raise ValueError()
                headers.update(extra)
            except (ValueError, TypeError):
                raise ValueError("Invalid extra header configuration") from None
        for name, value in headers.items():
            if (
                not isinstance(name, str)
                or not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", name)
                or name.lower() in {"host", "content-length", "transfer-encoding"}
                or not isinstance(value, str)
                or not value.isascii()
                or any(c in value for c in "\r\n")
            ):
                raise ValueError("Invalid header configuration")
        return headers


class FallbackBackend:
    """Use one configured backup after exhausted HTTP 429 retries, for this run.

    The backup shares the primary endpoint and key variable. A 429 does not
    establish whether a daily, per-minute or other quota has been exceeded.
    """

    def __init__(self, primary: ChatBackend, fallback_model: str = ""):
        self.primary = primary
        self.fallback_model = fallback_model.strip()
        self._active = primary
        self._backup = None
        self.switches = []

    @classmethod
    def from_env(cls, dotenv_path: str = ".env") -> FallbackBackend:
        primary = ChatBackend.from_env(dotenv_path)
        return cls(primary, os.getenv("LLM_FALLBACK_MODEL", ""))

    @property
    def active_model(self) -> str:
        return self._active.model

    @property
    def request_log(self) -> list:
        return self.primary.request_log + (self._backup.request_log if self._backup else [])

    def complete(self, *, system: str, payload: dict) -> dict:
        try:
            return self._active.complete(system=system, payload=payload)
        except BackendError as exc:
            if (
                exc.status_code != 429
                or self._backup is not None
                or not self.fallback_model
                or self.fallback_model == self.primary.model
            ):
                raise
            self._backup = replace(self.primary, model=self.fallback_model)
            # Share the same pacing history: a model switch cannot reset the gate.
            object.__setattr__(self._backup, "_rate_limiter", self.primary._rate_limiter)
            self._active = self._backup
            self.switches.append(
                {
                    "from": self.primary.model,
                    "to": self.fallback_model,
                    "reason": "http_429_after_retries",
                }
            )
            return self._active.complete(system=system, payload=payload)
