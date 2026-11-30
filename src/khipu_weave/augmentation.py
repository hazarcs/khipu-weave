"""LLM-assisted generation of synthetic training rows for small tabular datasets."""

from __future__ import annotations

import copy
import inspect
import json
import math
import warnings
from collections import Counter
from numbers import Integral
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted

from ._data import _key, _scalar
from ._prompts import AUGMENT_SYSTEM
from ._schema import invalid_value, validate_schema
from .backend import BackendError

REPORT_COLUMNS = ["attempt", "status", "reason", "record"]
PROMPT_FIELDS = (
    "type",
    "description",
    "categories",
    "unit",
    "minimum",
    "maximum",
    "nullable",
    "role",
)


def _unique(values: Sequence[Any]) -> list:
    """Preserve first-seen order while comparing JSON scalars."""
    seen, result = set(), []
    for value in values:
        key = _key(value)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _coerce(value: Any, spec: dict) -> Any:
    """Accept an integral float for an integer column; never guess otherwise."""
    if (
        value is not None
        and spec.get("type") == "integer"
        and isinstance(value, float)
        and math.isfinite(value)
        and value.is_integer()
    ):
        return int(value)
    return value


class LLMSyntheticExampleAugmenter(TransformerMixin, BaseEstimator):
    """Append validated LLM-generated rows to a small pandas training set.

    The estimator is API-agnostic. ``backend`` may be an object implementing
    ``complete(system=..., payload=...) -> dict`` (the convention used by the
    cleaning transformers) or a plain callable. A callable may accept the
    keyword arguments ``system`` and ``payload``, two positional arguments in
    that order, or one combined prompt string. It may return a dictionary or a
    JSON string.

    Parameters
    ----------
    backend : object or callable, optional
        Inference transport. If omitted, ``ChatBackend.from_env()`` is created
        lazily on the first generation request.
    schema : dict, optional
        Column rules in the same format as ``LLMDataCleaner``. Columns omitted
        from the mapping receive a conservative schema inferred from X.
    n_synthetic : int
        Target number of synthetic rows to append. Defaults to 10.
    samples_per_request : int
        Maximum rows requested from the model per call. Defaults to 5.
    max_attempts : int
        Maximum number of model calls used to reach ``n_synthetic``. Defaults
        to 20.
    context_rows : int
        Maximum number of real rows sent as few-shot examples. Defaults to 20.
    exclude_columns : sequence of str, optional
        Columns neither sent to the model nor generated. Appended rows receive
        missing values in these columns.
    target_column : str, optional
        Target stored as a column of X. It is sent and generated jointly with
        the other fields, which makes generation class-conditional.
    target_schema : dict, optional
        Schema override for an external ``y`` used with ``fit_resample``.
    random_state : int, RandomState instance or None, optional
        Controls example sampling and therefore the sequence of model calls.
    allow_partial : bool
        If True, return fewer than ``n_synthetic`` rows when attempts are
        exhausted or the provider remains unavailable (HTTP 503). If False
        (default), raise on either failure.
    deduplicate : bool
        Reject generated rows equal to a training row or an earlier synthetic
        row. Defaults to True.

    Attributes
    ----------
    schema_ : dict
        Schema used for validation and prompting, in input column order.
    synthetic_records_ : DataFrame
        Appended rows from the latest successful generation (excluding no
        columns; excluded fields contain missing values).
    synthetic_row_index_ : Index
        Index labels assigned to the appended rows.
    synthetic_targets_ : Series
        Generated targets when using ``fit_resample``; empty otherwise.
    n_synthetic_ : int
        Number of rows appended by the latest call.
    report_ : DataFrame
        Per-candidate audit trail with attempt, status, reason and record.

    Notes
    -----
    ``fit_transform(X, y)`` raises when a separate ``y`` is supplied because a
    scikit-learn transformer cannot lengthen ``y``. Use ``fit_resample(X, y)``
    for separate labels, or keep the target in X and call ``fit_transform(X)``.
    Model requests occur only during ``transform`` or ``fit_resample``.
    """

    def __init__(
        self,
        backend=None,
        schema=None,
        n_synthetic: int = 10,
        samples_per_request: int = 5,
        max_attempts: int = 20,
        context_rows: int = 20,
        exclude_columns=None,
        target_column: Optional[str] = None,
        target_schema=None,
        random_state=None,
        allow_partial: bool = False,
        deduplicate: bool = True,
    ):
        self.backend = backend
        self.schema = schema
        self.n_synthetic = n_synthetic
        self.samples_per_request = samples_per_request
        self.max_attempts = max_attempts
        self.context_rows = context_rows
        self.exclude_columns = exclude_columns
        self.target_column = target_column
        self.target_schema = target_schema
        self.random_state = random_state
        self.allow_partial = allow_partial
        self.deduplicate = deduplicate

    # ------------------------------------------------------------------ fit
    def _frame(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame with named columns")
        if not X.columns.is_unique or not all(isinstance(c, str) for c in X.columns):
            raise ValueError("Column names must be unique strings")
        if isinstance(X.index, pd.MultiIndex):
            raise ValueError("Use a single-level index; call reset_index() first")
        if X.empty:
            raise ValueError("Synthetic augmentation needs nonempty training data")

    def _clear(self) -> None:
        for attr in (
            "schema_",
            "feature_names_in_",
            "n_features_in_",
            "report_",
            "synthetic_records_",
            "synthetic_row_index_",
            "synthetic_targets_",
            "n_synthetic_",
            "target_name_",
            "target_schema_",
            "_backend",
            "_columns",
            "_visible",
            "_excluded",
            "_rng",
        ):
            self.__dict__.pop(attr, None)

    def _validate_params(self) -> None:
        for name, minimum in (
            ("samples_per_request", 1),
            ("max_attempts", 1),
            ("context_rows", 1),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.n_synthetic, bool)
            or not isinstance(self.n_synthetic, Integral)
            or self.n_synthetic < 0
        ):
            raise ValueError("n_synthetic must be a nonnegative integer")
        if not isinstance(self.allow_partial, bool) or not isinstance(self.deduplicate, bool):
            raise ValueError("allow_partial and deduplicate must be boolean")
        if self.target_column is not None and (
            not isinstance(self.target_column, str) or not self.target_column
        ):
            raise ValueError("target_column must be a nonempty string or None")
        if self.schema is not None and not isinstance(self.schema, dict):
            raise ValueError("schema must be a mapping or None")
        if self.target_schema is not None and not isinstance(self.target_schema, dict):
            raise ValueError("target_schema must be a mapping or None")
        if self.backend is not None and not (
            callable(self.backend) or callable(getattr(self.backend, "complete", None))
        ):
            raise TypeError("backend must be callable or provide complete(system=..., payload=...)")
        check_random_state(self.random_state)

    def _columns_param(self) -> tuple:
        value = self.exclude_columns
        if value is None:
            return ()
        if isinstance(value, str) or not isinstance(
            value, (list, tuple, set, pd.Index, np.ndarray)
        ):
            raise ValueError("exclude_columns must be a sequence of column names")
        columns = tuple(value)
        if any(not isinstance(c, str) for c in columns):
            raise ValueError("exclude_columns must contain only strings")
        if len(set(columns)) != len(columns):
            raise ValueError("exclude_columns must not contain duplicates")
        return columns

    def fit(self, X: pd.DataFrame, y=None):
        """Freeze the schema and sampling policy from training data only."""
        self._clear()
        self._validate_params()
        self._frame(X)
        if y is not None:
            target = np.asarray(y)
            if target.ndim != 1 or len(target) != len(X):
                raise ValueError("y must be one-dimensional and match the rows of X")
        excluded = self._columns_param()
        if any(column not in X for column in excluded):
            raise ValueError("Excluded column is absent from input")
        visible = [c for c in X.columns if c not in excluded]
        if not visible:
            raise ValueError("At least one visible column is required")
        if self.target_column is not None:
            if self.target_column not in X:
                raise ValueError("target_column is absent from input")
            if self.target_column in excluded:
                raise ValueError("target_column cannot be excluded")
        for column in visible:
            for value in X[column]:
                _scalar(value)

        provided = copy.deepcopy(self.schema) if self.schema is not None else {}
        # Only infer columns that the caller did not describe. Inference is a
        # fallback, not a pre-check: a supplied spec must be able to describe a
        # column that is legitimately mixed (for example a nullable text column
        # holding numbers and marker strings).
        schema = {
            column: (provided[column] if column in provided else self._infer_spec(X[column]))
            for column in visible
        }
        validate_schema(schema, visible)
        self.schema_ = schema
        self._columns = list(X.columns)
        self._visible = visible
        self._excluded = excluded
        self._backend = self.backend
        self._rng = check_random_state(self.random_state)
        self.n_features_in_ = len(self._columns)
        self.feature_names_in_ = np.asarray(self._columns, dtype=object)
        self.report_ = pd.DataFrame(columns=REPORT_COLUMNS)
        self.synthetic_records_ = pd.DataFrame(columns=self._columns)
        self.synthetic_row_index_ = pd.Index([])
        self.synthetic_targets_ = pd.Series(dtype=object)
        self.n_synthetic_ = 0
        return self

    # ------------------------------------------------------- schema inference
    @staticmethod
    def _infer_spec(series: pd.Series) -> dict:
        nullable = bool(series.isna().any())
        dtype = series.dtype
        if pd.api.types.is_bool_dtype(dtype):
            return {"type": "boolean", "nullable": nullable}
        if pd.api.types.is_datetime64_any_dtype(dtype):
            return {"type": "datetime", "nullable": nullable}
        if pd.api.types.is_integer_dtype(dtype):
            return {"type": "integer", "nullable": nullable}
        if pd.api.types.is_float_dtype(dtype):
            return {"type": "number", "nullable": nullable}
        values = [_scalar(v) for v in series.dropna()]
        if not values:
            return {"type": "string", "nullable": True}
        if all(isinstance(v, bool) for v in values):
            return {"type": "boolean", "nullable": nullable}
        if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            return {"type": "integer", "nullable": nullable}
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            return {"type": "number", "nullable": nullable}
        if all(isinstance(v, str) for v in values):
            spec = {"type": "string", "nullable": nullable}
            unique = _unique(values)
            if 1 <= len(unique) <= 20 and len(unique) <= max(2, len(values) // 2):
                spec.update(categories=unique, role="categorical")
            return spec
        raise ValueError(
            "Cannot infer one schema type for a mixed column; supply a schema or exclude it"
        )

    @staticmethod
    def _infer_target_spec(y: pd.Series) -> dict:
        values = [_scalar(v) for v in y]
        if all(isinstance(v, bool) for v in values):
            return {"type": "boolean", "nullable": False, "role": "categorical"}
        if all(isinstance(v, str) for v in values):
            unique = _unique(values)
            spec = {"type": "string", "nullable": False}
            if len(unique) <= 50:
                spec.update(categories=unique, role="categorical")
            return spec
        if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            spec = {"type": "integer", "nullable": False}
            unique = _unique(values)
            if len(unique) <= 10:
                spec.update(categories=unique, role="categorical")
            return spec
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            return {"type": "number", "nullable": False, "role": "quantity"}
        raise ValueError("Unsupported external target type; supply target_schema")

    @staticmethod
    def _unique_target_name(y: pd.Series, columns: Sequence[str]) -> str:
        name = y.name if isinstance(y.name, str) and y.name else "target"
        if name not in columns:
            return name
        index = 1
        while f"{name}_{index}" in columns:
            index += 1
        return f"{name}_{index}"

    # ----------------------------------------------------------- generation
    def _call_model(self, system: str, payload: dict) -> dict:
        if self._backend is None:
            from .backend import ChatBackend

            self._backend = ChatBackend.from_env()
        complete = getattr(self._backend, "complete", None)
        if callable(complete):
            result = complete(system=system, payload=payload)
        elif callable(self._backend):
            result = self._call_wrapper(self._backend, system, payload)
        else:
            raise TypeError("backend must be callable or provide complete(system=..., payload=...)")
        if isinstance(result, str):
            text = result.strip()
            if text.startswith("```") and text.endswith("```"):
                text = text[3:-3].strip()
                if text.startswith("json"):
                    text = text[4:].strip()
            try:
                result = json.loads(text)
            except (TypeError, ValueError):
                raise ValueError("Custom backend returned invalid JSON") from None
        return result

    @staticmethod
    def _call_wrapper(function, system: str, payload: dict) -> Any:
        prompt = system + "\n\nInput JSON:\n" + json.dumps(payload, allow_nan=False)
        try:
            parameters = list(inspect.signature(function).parameters.values())
        except (TypeError, ValueError):
            return function(system=system, payload=payload)
        names = {p.name for p in parameters if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
        if (
            any(p.kind is p.VAR_KEYWORD for p in parameters)
            or {
                "system",
                "payload",
            }
            <= names
        ):
            return function(system=system, payload=payload)
        positional = [
            p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if any(p.kind is p.VAR_POSITIONAL for p in parameters) or len(positional) >= 2:
            return function(system, payload)
        if len(positional) == 1:
            return function(prompt)
        raise TypeError("backend callable must accept (system, payload) or one prompt argument")

    def _sample_positions(self, X: pd.DataFrame, target_values: Optional[pd.Series]) -> list:
        count = len(X)
        if count <= self.context_rows:
            return list(range(count))
        if target_values is None:
            return self._rng.choice(count, size=self.context_rows, replace=False).tolist()
        groups: dict = {}
        for position, value in enumerate(target_values):
            groups.setdefault(_key(value), []).append(position)
        chosen: list = []
        for key in self._rng.permutation(list(groups)):
            take = max(1, self.context_rows // len(groups))
            take = min(take, len(groups[key]), self.context_rows - len(chosen))
            if take <= 0:
                break
            picked = self._rng.choice(groups[key], size=take, replace=False)
            chosen.extend(int(i) for i in picked)
        if len(chosen) < self.context_rows:
            remaining = [i for i in range(count) if i not in set(chosen)]
            extra = self._rng.choice(
                remaining,
                size=min(self.context_rows - len(chosen), len(remaining)),
                replace=False,
            )
            chosen.extend(int(i) for i in extra)
        return sorted(set(chosen))[: self.context_rows]

    def _category_counts(self, X: pd.DataFrame, specs: dict, external_target=None) -> dict:
        counts = {}
        for column, spec in specs.items():
            categories = spec.get("categories")
            if not categories:
                continue
            series = (
                external_target[1]
                if external_target is not None and column == external_target[0]
                else X[column]
            )
            observed = Counter(_key(value) for value in series)
            items = [
                {"value": value, "count": observed[_key(value)]}
                for value in categories
                if observed[_key(value)]
            ]
            if items:
                counts[column] = items
        return counts

    def _validate_candidate(
        self,
        candidate: Any,
        fields: Sequence[str],
        specs: dict,
        seen: set,
    ) -> tuple:
        if not isinstance(candidate, dict):
            return None, None, "Record is not an object"
        if set(candidate) != set(fields):
            missing = sorted(set(fields) - set(candidate))
            extra = sorted(set(candidate) - set(fields))
            detail = []
            if missing:
                detail.append("missing " + ", ".join(missing))
            if extra:
                detail.append("unexpected " + ", ".join(extra))
            return None, None, "Fields do not match schema: " + "; ".join(detail)
        cleaned = {}
        for field in fields:
            try:
                value = _scalar(candidate[field])
            except ValueError as exc:
                return None, None, f"{field}: {exc}"
            value = _coerce(value, specs[field])
            error = invalid_value(value, specs[field])
            if error:
                return None, None, f"{field}: {error}"
            cleaned[field] = value
        # Compare features, not an external target: identical features with a
        # different label are contradictory rather than useful diversity.
        key = tuple(_key(cleaned[field]) for field in self._visible)
        if self.deduplicate and key in seen:
            return None, key, "Duplicate of a training or earlier synthetic row"
        return cleaned, key, ""

    def _payload(
        self,
        specs: dict,
        fields: Sequence[str],
        examples: list,
        n_requested: int,
        target_name: Optional[str],
        category_counts: dict,
    ) -> dict:
        schema = {
            column: {
                k: copy.deepcopy(specs[column][k]) for k in PROMPT_FIELDS if k in specs[column]
            }
            for column in fields
        }
        payload = {
            "operation": "augment",
            "schema": schema,
            "examples": examples,
            "n_requested": n_requested,
        }
        if target_name is not None:
            payload["target"] = target_name
        if category_counts:
            payload["category_counts"] = category_counts
        return payload

    def _generate(self, X: pd.DataFrame, external_target=None) -> tuple:
        target_name = external_target[0] if external_target else self.target_column
        target_values = None
        if external_target is not None:
            target_values = external_target[1]
        elif self.target_column is not None:
            target_values = X[self.target_column]

        fields = list(self._visible)
        specs = dict(self.schema_)
        if external_target is not None:
            fields.append(external_target[0])
            specs[external_target[0]] = external_target[2]
        if target_name is not None:
            target_values = target_values if target_values is not None else X[target_name]

        category_counts = self._category_counts(X, specs, external_target)
        seen = set()
        if self.deduplicate:
            for position in range(len(X)):
                record = {column: _scalar(X[column].iloc[position]) for column in self._visible}
                seen.add(tuple(_key(record[field]) for field in self._visible))

        accepted_rows, accepted_targets, report = [], [], []
        attempts = 0
        request_size = int(self.samples_per_request)
        while len(accepted_rows) < int(self.n_synthetic) and attempts < int(self.max_attempts):
            attempts += 1
            want = min(request_size, int(self.n_synthetic) - len(accepted_rows))
            # Fresh training examples give deterministic providers a different batch context.
            examples = []
            for position in self._sample_positions(X, target_values):
                example = {column: _scalar(X[column].iloc[position]) for column in self._visible}
                if external_target is not None:
                    example[external_target[0]] = _scalar(external_target[1].iloc[position])
                examples.append(example)
            payload = self._payload(specs, fields, examples, want, target_name, category_counts)
            try:
                response = self._call_model(AUGMENT_SYSTEM, payload)
            except BackendError as exc:
                if exc.reason_code == "output_limit" and request_size > 1:
                    request_size = max(1, request_size // 2)
                    attempts -= 1
                    continue
                if self.allow_partial and exc.status_code == 503:
                    reason = "LLM provider unavailable (HTTP 503)"
                    report.append(
                        {
                            "attempt": attempts,
                            "status": "interrupted",
                            "reason": reason,
                            "record": None,
                        }
                    )
                    warnings.warn(
                        f"{reason}. Accepted {len(accepted_rows)} of {self.n_synthetic} synthetic rows.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    break
                raise
            if (
                not isinstance(response, dict)
                or set(response) != {"records"}
                or not isinstance(response["records"], list)
            ):
                raise ValueError("Expected an LLM JSON object with a single records array")
            if not response["records"]:
                report.append(
                    {
                        "attempt": attempts,
                        "status": "empty",
                        "reason": "Model returned no records",
                        "record": None,
                    }
                )
                continue
            for candidate in response["records"]:
                cleaned, key, reason = self._validate_candidate(candidate, fields, specs, seen)
                if cleaned is None:
                    report.append(
                        {
                            "attempt": attempts,
                            "status": "rejected",
                            "reason": reason,
                            "record": candidate,
                        }
                    )
                    continue
                if len(accepted_rows) >= int(self.n_synthetic):
                    report.append(
                        {
                            "attempt": attempts,
                            "status": "unused",
                            "reason": "Requested number of rows already reached",
                            "record": candidate,
                        }
                    )
                    continue
                row = {column: cleaned.get(column) for column in self._columns}
                accepted_rows.append(row)
                if external_target is not None:
                    accepted_targets.append(cleaned[external_target[0]])
                if self.deduplicate:
                    seen.add(key)
                report.append(
                    {
                        "attempt": attempts,
                        "status": "accepted",
                        "reason": "Validated against the fitted schema",
                        "record": candidate,
                    }
                )
        return accepted_rows, accepted_targets, report

    # -------------------------------------------------------------- assembly
    def _synthetic_index(self, existing: pd.Index, count: int) -> pd.Index:
        if count == 0:
            return pd.RangeIndex(0)
        if isinstance(existing, pd.RangeIndex) and existing.step == 1:
            start = existing.start + len(existing)
            return pd.RangeIndex(start, start + count)
        used = set(existing.tolist())
        labels = []
        if pd.api.types.is_numeric_dtype(existing.dtype):
            numeric = pd.to_numeric(pd.Series(existing), errors="coerce").dropna()
            start = int(numeric.max()) + 1 if len(numeric) else 0
            while len(labels) < count:
                if start not in used:
                    labels.append(start)
                start += 1
            return pd.Index(labels)
        index = 0
        while len(labels) < count:
            label = f"__synthetic_{index}"
            if label not in used:
                labels.append(label)
            index += 1
        return pd.Index(labels)

    def _finalize(
        self,
        X: pd.DataFrame,
        rows: list,
        targets: list,
        report: list,
        external_name: Optional[str] = None,
    ) -> pd.DataFrame:
        index = self._synthetic_index(X.index, len(rows))
        synthetic = pd.DataFrame(rows, columns=self._columns)
        synthetic.index = index
        self.report_ = pd.DataFrame(report, columns=REPORT_COLUMNS)
        self.synthetic_records_ = synthetic
        self.synthetic_row_index_ = index
        self.n_synthetic_ = len(rows)
        if external_name is not None:
            self.synthetic_targets_ = pd.Series(targets, index=index, name=external_name)
        else:
            self.synthetic_targets_ = pd.Series(dtype=object)
        augmented = pd.concat([X.copy(deep=True), synthetic], axis=0) if rows else X.copy(deep=True)
        if len(rows) < int(self.n_synthetic) and not self.allow_partial:
            raise ValueError(
                f"Generated {len(rows)} of {int(self.n_synthetic)} requested rows after "
                f"{int(self.max_attempts)} attempts; inspect report_ or allow_partial=True"
            )
        return augmented

    # -------------------------------------------------------------- public API
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Append LLM-generated rows to X without modifying the input object."""
        check_is_fitted(self, ["schema_", "feature_names_in_"])
        self._frame(X)
        if list(X.columns) != self._columns:
            raise ValueError("Input columns and order must match fitted data")
        if int(self.n_synthetic) == 0:
            return self._finalize(X, [], [], [])
        rows, _, report = self._generate(X)
        return self._finalize(X, rows, [], report)

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params):
        """Fit and augment; a separate y must use ``fit_resample`` instead."""
        if y is not None:
            raise ValueError(
                "A separate y cannot be enlarged by a scikit-learn transformer; "
                "call fit_resample(X, y) or keep the target in X and call fit_transform(X)"
            )
        return self.fit(X, **fit_params).transform(X)

    def fit_resample(self, X: pd.DataFrame, y):
        """Fit, augment X and return ``(X_augmented, y_augmented)``.

        The external target is shown to the model with the examples and is
        generated jointly with the features, but is not added to X. Use this
        method when the target is not already a column of X.
        """
        if self.target_column is not None:
            raise ValueError(
                "target_column is already part of X; call fit_transform(X) and use that column"
            )
        if y is None:
            raise ValueError("fit_resample requires y")
        if isinstance(y, pd.DataFrame):
            raise ValueError("y must be one-dimensional")
        if isinstance(y, pd.Series):
            y_series = y.copy(deep=True)
        else:
            array = np.asarray(y)
            if array.ndim != 1:
                raise ValueError("y must be one-dimensional")
            y_series = pd.Series(array)
        if len(y_series) != len(X):
            raise ValueError("y must match the rows of X")
        if y_series.isna().any():
            raise ValueError("External target contains missing values")

        self.fit(X, y_series)
        name = self._unique_target_name(y_series, self._columns)
        spec = copy.deepcopy(self.target_schema) if self.target_schema is not None else None
        spec = spec if spec is not None else self._infer_target_spec(y_series)
        spec = dict(spec)
        spec.setdefault("nullable", False)
        try:
            validate_schema({name: spec}, [name])
        except ValueError as exc:
            raise ValueError("Invalid target_schema: " + str(exc)) from None
        for position, value in enumerate(y_series):
            error = invalid_value(_scalar(value), spec)
            if error:
                raise ValueError(
                    f"Training target at position {position} does not match target_schema: {error}"
                )

        rows, targets, report = self._generate(X, (name, y_series, spec))
        augmented = self._finalize(X, rows, targets, report, external_name=name)
        self.target_name_ = name
        self.target_schema_ = spec
        self.synthetic_targets_ = self.synthetic_targets_.rename(y_series.name)
        if isinstance(y, pd.Series):
            y_augmented = pd.concat([y_series, self.synthetic_targets_], axis=0)
        else:
            y_augmented = np.concatenate([np.asarray(y), np.asarray(targets)])
        return augmented, y_augmented

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        if input_features is not None and list(input_features) != self._columns:
            raise ValueError("Feature names must match fitted columns")
        return self.feature_names_in_.copy()
