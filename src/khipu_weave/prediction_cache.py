"""Cache exact LLM responses and reusable tabular experiment preparations."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Callable, Optional, Union

import numpy as np
import pandas as pd

from .augmentation import LLMSyntheticExampleAugmenter
from .backend import ChatBackend

_CACHE_VERSION = 1
_MODEL_SETTINGS = (
    "base_url",
    "model",
    "api_format",
    "api_version",
    "api_key_env",
    "auth_header",
    "auth_scheme",
    "extra_headers_env",
    "temperature",
    "max_tokens",
    "json_mode",
    "system_role",
    "token_parameter",
)


class CacheMissError(RuntimeError):
    """A response was unavailable while live inference was disabled."""


def _json(value) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _digest(value) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _write(path: Path, value) -> None:
    contents = _json(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(contents)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _encode(value):
    if value is pd.NA:
        return {"NA": None}
    if value is pd.NaT:
        return {"NaT": None}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": repr(value)}
    if isinstance(value, pd.Timestamp):
        return {"timestamp": value.isoformat()}
    if isinstance(value, pd.Timedelta):
        return {"timedelta": value.isoformat()}
    if isinstance(value, datetime):
        return {"datetime": value.isoformat()}
    if isinstance(value, date):
        return {"date": value.isoformat()}
    if isinstance(value, Decimal):
        return {"decimal": str(value)}
    if isinstance(value, tuple):
        return {"tuple": [_encode(item) for item in value]}
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {"mapping": [[_encode(key), _encode(item)] for key, item in value.items()]}
    return value


_DECODE_SCALAR = {
    "NA": lambda _: pd.NA,
    "NaT": lambda _: pd.NaT,
    "float": float,
    "timestamp": pd.Timestamp,
    "timedelta": pd.Timedelta,
    "datetime": datetime.fromisoformat,
    "date": date.fromisoformat,
    "decimal": Decimal,
}


def _decode(value):
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if isinstance(value, dict):
        ((kind, data),) = value.items()
        if kind == "tuple":
            return tuple(_decode(item) for item in data)
        if kind == "mapping":
            return {_decode(key): _decode(item) for key, item in data}
        return _DECODE_SCALAR[kind](data)
    return value


def _array_data(array) -> dict:
    dtype = array.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return {
            "dtype": "category",
            "categories": _index_data(dtype.categories),
            "ordered": dtype.ordered,
            "codes": array.codes.tolist(),
        }
    data = {"dtype": str(dtype), "values": [_encode(value) for value in array]}
    if isinstance(dtype, pd.StringDtype):
        data["storage"] = dtype.storage
    return data


def _restore_array(data: dict):
    dtype = data["dtype"]
    if dtype == "category":
        return pd.Categorical.from_codes(
            data["codes"], categories=_restore_index(data["categories"]), ordered=data["ordered"]
        )
    if dtype == "string" and "storage" in data:
        dtype = pd.StringDtype(storage=data["storage"])
    return pd.Series([_decode(value) for value in data["values"]], dtype=dtype).array


def _index_data(index: pd.Index) -> dict:
    if isinstance(index, pd.RangeIndex):
        return {"range": [index.start, index.stop, index.step], "name": _encode(index.name)}
    if isinstance(index, pd.MultiIndex):
        return {
            "levels": [_index_data(level) for level in index.levels],
            "codes": [codes.tolist() for codes in index.codes],
            "names": [_encode(name) for name in index.names],
        }
    return {"array": _array_data(index.array), "name": _encode(index.name)}


def _restore_index(data: dict) -> pd.Index:
    if "range" in data:
        return pd.RangeIndex(*data["range"], name=_decode(data["name"]))
    if "levels" in data:
        return pd.MultiIndex(
            levels=[_restore_index(level) for level in data["levels"]],
            codes=data["codes"],
            names=[_decode(name) for name in data["names"]],
        )
    return pd.Index(_restore_array(data["array"]), name=_decode(data["name"]), tupleize_cols=False)


def _frame_data(frame: pd.DataFrame) -> dict:
    return {
        "index": _index_data(frame.index),
        "columns": _index_data(frame.columns),
        "arrays": [_array_data(column.array) for _, column in frame.items()],
    }


def _restore_frame(data: dict) -> pd.DataFrame:
    index = _restore_index(data["index"])
    arrays = {position: _restore_array(array) for position, array in enumerate(data["arrays"])}
    frame = pd.DataFrame(arrays, index=index)
    frame.columns = _restore_index(data["columns"])
    return frame


class _CachedBackend:
    def __init__(self, cache: PredictionCache, backend, validate_response):
        self._cache = cache
        self._backend = backend
        self._validate_response = validate_response
        self._augmentation_occurrences: dict[str, int] = {}

    def _resolve(self):
        if self._backend is None:
            self._backend = ChatBackend.from_env()
        return self._backend

    def complete(self, *, system: str, payload: dict) -> Union[dict, str]:
        return self._cache._complete(self, system, payload)

    def __deepcopy__(self, memo):
        # Estimator clones share the notebook session's cache and request counters.
        return self

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def _accepts(self, payload: dict, response) -> bool:
        return _valid_response(response) and (
            self._validate_response is None or self._validate_response(payload, response)
        )


def _identity(backend) -> Optional[dict]:
    if isinstance(backend, _CachedBackend):
        try:
            backend = backend._resolve()
        except ValueError:
            return None
    if backend is None:
        return None
    cls = type(backend)
    identity = {"type": f"{cls.__module__}.{cls.__qualname__}"}
    if isinstance(backend, ChatBackend):
        identity.update({field: getattr(backend, field) for field in _MODEL_SETTINGS})
    else:
        identity["model"] = getattr(backend, "model", None)
        if hasattr(backend, "__qualname__"):
            identity["callable"] = f"{backend.__module__}.{backend.__qualname__}"
    return identity


def _attempts(backend) -> Optional[int]:
    log = getattr(backend, "request_log", None)
    return len(log) if isinstance(log, list) else None


def _valid_response(response) -> bool:
    if isinstance(response, dict):
        return True
    if isinstance(response, str):
        text = response.strip()
        if text.startswith("```") and text.endswith("```"):
            text = text[3:-3].strip().removeprefix("json").lstrip()
        try:
            return isinstance(json.loads(text), dict)
        except json.JSONDecodeError:
            return False
    return False


class PredictionCache:
    """Persist reusable experiment work and count this session's live API attempts."""

    def __init__(self, directory: Optional[Union[str, Path]] = None, *, allow_live: bool = True):
        self.directory = Path(directory) if directory is not None else None
        self.allow_live = allow_live
        self.api_requests = 0
        self.response_hits = 0
        self._request_lock = Lock()

    def wrap(
        self,
        backend,
        *,
        validate_response: Optional[Callable[[dict, Union[dict, str]], bool]] = None,
    ) -> _CachedBackend:
        """Track a transport and optionally validate responses before caching or reusing them."""
        if isinstance(backend, _CachedBackend):
            if backend._cache is self and validate_response is None:
                return backend
            if validate_response is None:
                validate_response = backend._validate_response
            backend = backend._backend
        return _CachedBackend(self, backend, validate_response)

    def _complete(self, wrapped: _CachedBackend, system: str, payload: dict) -> Union[dict, str]:
        with self._request_lock:
            try:
                backend = wrapped._resolve()
            except ValueError:
                if self.allow_live:
                    raise
                raise CacheMissError(
                    "LLM response cache miss with live requests disabled"
                ) from None
            path = None
            if self.directory is not None:
                key = _digest([_CACHE_VERSION, _identity(backend), system, payload])
                # Identical augmentation prompts within one fit can generate distinct rows.
                if payload.get("operation") == "augment":
                    occurrence = wrapped._augmentation_occurrences.get(key, 0)
                    wrapped._augmentation_occurrences[key] = occurrence + 1
                    key = f"{key}-{occurrence}"
                path = self.directory / "responses" / f"{key}.json"
                saved = _read(path)
                if wrapped._accepts(payload, saved):
                    self.response_hits += 1
                    return saved
            if not self.allow_live:
                raise CacheMissError("LLM response cache miss with live requests disabled")

            before = _attempts(backend)
            try:
                complete = getattr(backend, "complete", None)
                if callable(complete):
                    response = complete(system=system, payload=payload)
                else:
                    response = LLMSyntheticExampleAugmenter._call_wrapper(backend, system, payload)
            finally:
                after = _attempts(backend)
                self.api_requests += 1 if before is None or after is None else after - before
            if path is not None and wrapped._accepts(payload, response):
                _write(path, response)
            return response

    def prepare(
        self,
        name: str,
        inputs: dict[str, pd.DataFrame],
        settings: dict,
        build: Callable[[], dict[str, pd.DataFrame]],
        *,
        backend=None,
        cache_when: Optional[Callable[[dict[str, pd.DataFrame]], bool]] = None,
    ) -> tuple[dict[str, pd.DataFrame], bool]:
        """Return stage tables and whether they were restored from a matching cache entry."""
        if self.directory is None:
            return build(), False
        try:
            key = _digest(
                [
                    _CACHE_VERSION,
                    name,
                    _identity(backend),
                    _encode(settings),
                    {label: _digest(_frame_data(frame)) for label, frame in inputs.items()},
                ]
            )
        except (TypeError, ValueError):
            return build(), False

        path = self.directory / "prepared" / f"{key}.json"
        saved = _read(path)
        if isinstance(saved, dict):
            try:
                return {label: _restore_frame(data) for label, data in saved.items()}, True
            except (KeyError, TypeError, ValueError, OverflowError):
                pass

        result = build()
        if cache_when is None or cache_when(result):
            try:
                _write(path, {label: _frame_data(frame) for label, frame in result.items()})
            except (TypeError, ValueError):
                # Custom estimator settings and object cells can be usable without a disk cache.
                pass
        return result, False
