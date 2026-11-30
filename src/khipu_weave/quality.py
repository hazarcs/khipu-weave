"""Row-preserving local quality checks and explicitly labeled estimation."""

from __future__ import annotations

import copy
import math
import re
import unicodedata
from fractions import Fraction
from typing import Any, Optional

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ._data import REPORT_COLUMNS, _key, _scalar
from ._schema import invalid_value
from .verification import _parse, validate_sum_rules

ROLES = {"identifier", "categorical", "quantity", "ordinal", "datetime", "boolean", "text"}
MARKER_CANDIDATES = {"?", "n/a", "na", "null", "none", "unknown", "missing", "-", ""}


def finding(
    operation: str,
    frame: pd.DataFrame,
    row: Optional[int],
    column: Optional[str],
    proposed: Any,
    status: str,
    reason: str,
    verification: str = "verified",
    engine: str = "python",
) -> dict:
    return {
        "operation": operation,
        "row_position": row,
        "row_index": frame.index[row] if row is not None else None,
        "column": column,
        "original": _scalar(frame[column].iloc[row]) if row is not None and column else None,
        "proposed": proposed,
        "status": status,
        "reason": reason,
        "evidence": [],
        "verification": verification,
        "engine": engine,
    }


def _quantity(value: Any, spec: Optional[dict] = None) -> Optional[Fraction]:
    value = _scalar(value)
    if value is None or isinstance(value, bool):
        return None
    settings = {"type": "number", **(spec or {})}
    settings["type"] = "number"
    settings.pop("categories", None)
    return _parse(value, settings)


def number(value: Any, spec: Optional[dict] = None) -> Optional[float]:
    parsed = _quantity(value, spec)
    if parsed is None:
        return None
    try:
        result = float(parsed)
    except (ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


class _FrameTransformer(TransformerMixin, BaseEstimator):
    def __init__(self, columns=None, exclude_columns=None, mode="apply"):
        self.columns, self.exclude_columns, self.mode = columns, exclude_columns, mode

    def _start(self, X: pd.DataFrame) -> None:
        if (
            not isinstance(X, pd.DataFrame)
            or not X.columns.is_unique
            or not all(isinstance(c, str) for c in X)
        ):
            raise ValueError("Expected a DataFrame with unique string columns")
        if self.mode not in {"apply", "propose"}:
            raise ValueError("mode must be apply or propose")
        excluded = list(self.exclude_columns or [])
        selected = list(X.columns if self.columns is None else self.columns)
        if any(c not in X for c in excluded + selected) or len(set(selected)) != len(selected):
            raise ValueError("Selected/excluded columns must exist and be unique")
        self.columns_ = [c for c in selected if c not in excluded]
        self.feature_names_in_ = X.columns.to_numpy(copy=True)
        self.n_features_in_ = len(X.columns)
        self.report_ = pd.DataFrame(columns=REPORT_COLUMNS)

    def _check(self, X: pd.DataFrame) -> None:
        check_is_fitted(self, "columns_")
        if not isinstance(X, pd.DataFrame) or list(X.columns) != list(self.feature_names_in_):
            raise ValueError("Transform columns must match fitted columns in order")

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        if input_features is not None and list(input_features) != list(self.feature_names_in_):
            raise ValueError("Feature names must match fitted columns")
        return self.feature_names_in_.copy()


class ColumnProfiler(_FrameTransformer):
    """Infer conservative roles and report structural problems without dropping fields."""

    def __init__(self, roles=None, schema=None, exclude_columns=None):
        super().__init__(exclude_columns=exclude_columns)
        self.roles, self.schema = roles, schema

    def fit(self, X: pd.DataFrame, y=None):
        self._start(X)
        if self.roles is not None and not isinstance(self.roles, dict):
            raise ValueError("roles must be a mapping")
        overrides = dict(self.roles or {})
        if any(c not in self.columns_ or r not in ROLES for c, r in overrides.items()):
            raise ValueError("roles must map visible columns to supported role names")
        self.roles_, columns = {}, {}
        for c in self.columns_:
            spec = (self.schema or {}).get(c, {})
            values = X[c].dropna()
            text = values.astype(str).str.strip()
            unique = int(values.nunique())
            if c in overrides:
                role, origin = overrides[c], "configured"
            elif spec.get("role") in ROLES:
                role, origin = spec["role"], "inferred"
            else:
                origin = "heuristic"
                if text.str.fullmatch(r"[+-]?0\d+").any() or re.search(
                    r"(?:^|[_\s])(id|pid|code|order)$", c, re.I
                ):
                    role = "identifier"
                elif spec.get("type") == "boolean" or pd.api.types.is_bool_dtype(X[c]):
                    role = "boolean"
                elif spec.get("type") == "datetime" or pd.api.types.is_datetime64_any_dtype(X[c]):
                    role = "datetime"
                elif len(values) and all(number(v, spec) is not None for v in values):
                    role = (
                        "ordinal"
                        if len(values) >= 20 and unique <= min(10, len(values) // 5)
                        else "quantity"
                    )
                else:
                    role = "categorical" if unique <= max(10, len(X) // 5) else "text"
            self.roles_[c] = role
            columns[c] = {
                "role": role,
                "role_origin": origin,
                "missing": int(X[c].isna().sum()),
                "unique": unique,
                "empty": len(values) == 0,
                "constant": unique == 1,
            }
        # Hash buckets avoid comparing every pair of wide, unrelated columns.
        buckets, duplicates = {}, []
        for c in self.columns_:
            signature = tuple(_key(v) for v in X[c])
            buckets.setdefault(signature, []).append(c)
        duplicates = [group for group in buckets.values() if len(group) > 1]
        self.profile_ = {"rows": len(X), "columns": columns, "duplicate_columns": duplicates}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check(X)
        return X.copy(deep=True)


class TextCleaner(_FrameTransformer):
    """NFC, surrounding whitespace and invisible import artifacts; IDs are protected."""

    def __init__(
        self, columns=None, exclude_columns=None, mode="apply", roles=None, collapse_spaces=False
    ):
        super().__init__(columns, exclude_columns, mode)
        self.roles, self.collapse_spaces = roles, collapse_spaces

    def fit(self, X: pd.DataFrame, y=None):
        self._start(X)
        self.roles_ = (
            ColumnProfiler(roles=self.roles, exclude_columns=self.exclude_columns).fit(X).roles_
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check(X)
        result, reports = X.copy(deep=True), []
        for c in self.columns_:
            if self.roles_[c] == "identifier":
                continue
            for r, value in enumerate(X[c]):
                if not isinstance(value, str):
                    continue
                cleaned = (
                    unicodedata.normalize("NFC", value)
                    .replace("\u200b", "")
                    .replace("\ufeff", "")
                    .strip()
                )
                if self.collapse_spaces:
                    cleaned = re.sub(r"\s+", " ", cleaned)
                if value != cleaned:
                    reports.append(
                        finding(
                            "text",
                            X,
                            r,
                            c,
                            cleaned,
                            "applied" if self.mode == "apply" else "proposed",
                            "Configured text hygiene; letter case and identifier spelling preserved",
                        )
                    )
                    if self.mode == "apply":
                        result.iat[r, result.columns.get_loc(c)] = cleaned
        self.report_ = pd.DataFrame(reports, columns=REPORT_COLUMNS)
        return result


class MissingValueNormalizer(_FrameTransformer):
    """Normalize declared per-column markers; undeclared candidates only request review."""

    def __init__(self, markers=None, exclude_columns=None, mode="apply"):
        super().__init__(exclude_columns=exclude_columns, mode=mode)
        self.markers = markers

    def fit(self, X: pd.DataFrame, y=None):
        self._start(X)
        if not isinstance(self.markers or {}, dict):
            raise ValueError("markers must map columns to literal marker lists")
        self.markers_ = {}
        for c, values in (self.markers or {}).items():
            if c not in self.columns_ or not isinstance(values, (list, tuple)):
                raise ValueError("Markers need visible columns and literal marker lists")
            self.markers_[c] = {_key(v) for v in values}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check(X)
        result, reports = X.copy(deep=True), []
        for c in self.columns_:
            for r, value in enumerate(X[c]):
                if _scalar(value) is None:
                    continue
                approved = _key(value) in self.markers_.get(c, set())
                candidate = isinstance(value, str) and value.strip().casefold() in MARKER_CANDIDATES
                if approved or candidate:
                    status = (
                        ("applied" if self.mode == "apply" else "proposed")
                        if approved
                        else "flagged"
                    )
                    reports.append(
                        finding(
                            "missing_marker",
                            X,
                            r,
                            c,
                            None,
                            status,
                            "Declared missing marker"
                            if approved
                            else "Possible missing marker; retained because column meaning is not established",
                            "declared" if approved else "unverified",
                        )
                    )
                    if approved and self.mode == "apply":
                        result[c] = result[c].astype(object)
                        result.iat[r, result.columns.get_loc(c)] = None
        self.report_ = pd.DataFrame(reports, columns=REPORT_COLUMNS)
        return result


class StatisticalOutlierDetector(_FrameTransformer):
    """Fit IQR/MAD bounds on training quantities; report candidates without editing."""

    def __init__(
        self,
        columns=None,
        exclude_columns=None,
        method="iqr",
        threshold=None,
        roles=None,
        schema=None,
    ):
        super().__init__(columns, exclude_columns)
        self.method, self.threshold, self.roles, self.schema = method, threshold, roles, schema

    def fit(self, X: pd.DataFrame, y=None):
        self._start(X)
        if self.method not in {"iqr", "mad"}:
            raise ValueError("Outlier method must be iqr or mad")
        threshold = (
            self.threshold if self.threshold is not None else 1.5 if self.method == "iqr" else 3.5
        )
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or threshold <= 0
        ):
            raise ValueError("Outlier threshold must be finite and positive")
        roles = (
            ColumnProfiler(
                roles=self.roles, schema=self.schema, exclude_columns=self.exclude_columns
            )
            .fit(X)
            .roles_
        )
        self.bounds_, self.schema_ = {}, copy.deepcopy(self.schema or {})
        for c in self.columns_:
            if roles[c] == "identifier" or (self.columns is None and roles[c] != "quantity"):
                continue
            values = pd.Series([number(v, self.schema_.get(c)) for v in X[c]], dtype=float).dropna()
            if len(values) < 5:
                continue
            if self.method == "iqr":
                low, high = values.quantile(0.25), values.quantile(0.75)
                width = high - low
                self.bounds_[c] = (float(low - threshold * width), float(high + threshold * width))
            else:
                median = values.median()
                mad = (values - median).abs().median()
                radius = threshold * mad / 0.6744897501960817
                self.bounds_[c] = (float(median - radius), float(median + radius))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check(X)
        reports = []
        for c, (low, high) in self.bounds_.items():
            for r, value in enumerate(X[c]):
                parsed = number(value, self.schema_.get(c))
                if parsed is not None and not low <= parsed <= high:
                    reports.append(
                        finding(
                            "outlier",
                            X,
                            r,
                            c,
                            None,
                            "flagged",
                            f"Statistical candidate outside fitted {self.method} bounds [{low:g}, {high:g}]; rarity does not establish an error",
                            "statistical",
                        )
                    )
        self.report_ = pd.DataFrame(reports, columns=REPORT_COLUMNS)
        return X.copy(deep=True)


class OptionalImputer(_FrameTransformer):
    """Explicit median/mode/constant estimation with frozen training statistics."""

    def __init__(
        self,
        strategies=None,
        fill_values=None,
        exclude_columns=None,
        mode="apply",
        schema=None,
        roles=None,
    ):
        super().__init__(exclude_columns=exclude_columns, mode=mode)
        self.strategies, self.fill_values, self.schema = strategies, fill_values, schema
        self.roles = roles

    def fit(self, X: pd.DataFrame, y=None):
        self._start(X)
        self.values_, self.unavailable_ = {}, {}
        roles = (
            ColumnProfiler(
                roles=self.roles, schema=self.schema, exclude_columns=self.exclude_columns
            )
            .fit(X)
            .roles_
        )
        for c, strategy in (self.strategies or {}).items():
            if c not in self.columns_ or strategy not in {"median", "most_frequent", "constant"}:
                raise ValueError(
                    "Imputation needs visible columns and median/most_frequent/constant"
                )
            if roles[c] == "identifier":
                raise ValueError("Identifiers must not be statistically imputed")
            values = X[c].dropna()
            if strategy == "constant":
                if c not in (self.fill_values or {}):
                    raise ValueError("Constant imputation needs an explicit fill value")
                self.values_[c] = _scalar(self.fill_values[c])
            elif strategy == "median":
                parsed = pd.Series(
                    [number(v, (self.schema or {}).get(c)) for v in values], dtype=float
                ).dropna()
                if len(parsed) != len(values):
                    raise ValueError("Median imputation requires parseable numeric training values")
                self.values_[c] = float(parsed.median()) if len(parsed) else None
            else:
                modes = values.mode()
                self.values_[c] = _scalar(modes.iloc[0]) if len(modes) else None
            spec = (self.schema or {}).get(c)
            candidate = self.values_[c]
            if spec and candidate is not None:
                if (
                    spec["type"] == "integer"
                    and isinstance(candidate, float)
                    and candidate.is_integer()
                ):
                    candidate = int(candidate)
                    self.values_[c] = candidate
                if invalid_value(candidate, spec):
                    self.values_[c] = None
                    self.unavailable_[c] = (
                        "Estimated value would violate the declared column schema; missing value preserved"
                    )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check(X)
        result, reports = X.copy(deep=True), []
        for c, value in self.values_.items():
            for r, original in enumerate(X[c]):
                if _scalar(original) is not None:
                    continue
                status = (
                    "unresolved"
                    if value is None
                    else "applied"
                    if self.mode == "apply"
                    else "proposed"
                )
                reports.append(
                    finding(
                        "imputation",
                        X,
                        r,
                        c,
                        value,
                        status,
                        "Estimated from fitted training policy; not a recovered fact"
                        if value is not None
                        else self.unavailable_.get(
                            c, "No training statistic available; missing value preserved"
                        ),
                        "estimated",
                    )
                )
                if value is not None and self.mode == "apply":
                    result[c] = result[c].astype(object)
                    result.iat[r, result.columns.get_loc(c)] = value
        self.report_ = pd.DataFrame(reports, columns=REPORT_COLUMNS)
        return result


class ConsistencyChecker(_FrameTransformer):
    """Check declarative component sums with absolute tolerance, never generated code."""

    def __init__(self, rules=None, schema=None, exclude_columns=None):
        super().__init__(exclude_columns=exclude_columns)
        self.rules, self.schema = rules, schema

    def fit(self, X: pd.DataFrame, y=None):
        self._start(X)
        self.rules_ = validate_sum_rules(self.rules or [], self.columns_)
        self.schema_ = copy.deepcopy(self.schema or {})
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check(X)
        reports = []
        for rule in self.rules_:
            c = rule["total"]
            for r in range(len(X)):
                values = [
                    _quantity(X[col].iloc[r], self.schema_.get(col)) for col in [c, *rule["parts"]]
                ]
                if any(v is None for v in values):
                    status, reason = "unresolved", "Missing or unparseable sum operands"
                elif abs(values[0] - sum(values[1:])) > Fraction(str(rule["tolerance"])):
                    status, reason = "flagged", "Components do not sum to the declared total"
                else:
                    continue
                reports.append(
                    finding(
                        "consistency",
                        X,
                        r,
                        c,
                        None,
                        status,
                        rule["name"] + ": " + reason,
                        "declared_rule",
                    )
                )
        self.report_ = pd.DataFrame(reports, columns=REPORT_COLUMNS)
        return X.copy(deep=True)
