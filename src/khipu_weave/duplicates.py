"""Duplicate candidates and bounded semantic pair review; no implicit row deletion."""

from __future__ import annotations

import copy
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

import pandas as pd

from ._data import _key, _scalar
from ._prompts import PAIR_SYSTEM
from .quality import ColumnProfiler, _FrameTransformer
from .verification import _parse


def _normalized(value: Any, role: str = "text", spec: dict = None) -> str:
    scalar = _scalar(value)
    if scalar is None or role == "identifier":
        return _key(scalar)
    if role == "quantity":
        parsed = _parse(scalar, spec or {"type": "number"})
        if parsed is not None:
            return "number:" + str(parsed)
    if isinstance(scalar, str):
        return (
            "text:" + re.sub(r"\s+", " ", unicodedata.normalize("NFC", scalar).strip()).casefold()
        )
    return _key(scalar)


class DuplicateDetector(_FrameTransformer):
    """Report exact and normalized row groups over explicitly selected visible columns."""

    def __init__(self, columns=None, exclude_columns=None, roles=None, schema=None):
        super().__init__(columns, exclude_columns)
        self.roles, self.schema = roles, schema

    def fit(self, X: pd.DataFrame, y=None):
        self._start(X)
        if not self.columns_:
            raise ValueError("Duplicate detection needs at least one comparison column")
        self.roles_ = (
            ColumnProfiler(
                roles=self.roles, schema=self.schema, exclude_columns=self.exclude_columns
            )
            .fit(X)
            .roles_
        )
        self.schema_ = copy.deepcopy(self.schema or {})
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check(X)
        self.groups_, reports, seen = [], [], set()
        for kind in ("exact", "normalized"):
            buckets = {}
            for row in range(len(X)):
                values = [X[c].iloc[row] for c in self.columns_]
                # Rows lacking every comparison value cannot establish identity.
                if all(_scalar(v) is None for v in values):
                    continue
                key = tuple(
                    _key(v)
                    if kind == "exact"
                    else _normalized(v, self.roles_[c], self.schema_.get(c))
                    for c, v in zip(self.columns_, values)
                )
                buckets.setdefault(key, []).append(row)
            for rows in buckets.values():
                if len(rows) < 2 or tuple(rows) in seen:
                    continue
                seen.add(tuple(rows))
                group = {
                    "group_id": "g" + str(len(self.groups_)),
                    "kind": kind,
                    "rows": rows,
                    "columns": list(self.columns_),
                }
                self.groups_.append(group)
                for row in rows:
                    reports.append(
                        {
                            "group_id": group["group_id"],
                            "kind": kind,
                            "row_position": row,
                            "row_index": X.index[row],
                            "status": "candidate",
                            "reason": "Repeated comparison values; repeated entities/observations may be legitimate",
                        }
                    )
        self.report_ = pd.DataFrame(
            reports, columns=["group_id", "kind", "row_position", "row_index", "status", "reason"]
        )
        return X.copy(deep=True)


def drop_duplicate_rows(X: pd.DataFrame, y=None, *, columns=None, normalized: bool = False):
    """Explicit curation utility returning (X_kept, y_kept, positional_keep_mask).

    Unlike a transformer this deliberately removes rows. The caller decides
    whether matching observations should be removed and which columns define one.
    y is sliced by position, never by potentially duplicated index labels.
    """
    if y is not None and len(y) != len(X):
        raise ValueError("X and y must have the same row count")
    detector = DuplicateDetector(columns=columns).fit(X)
    detector.transform(X)
    mask = pd.Series(True, index=X.index, dtype=bool)
    for group in detector.groups_:
        if group["kind"] == "exact" or normalized:
            for pos in group["rows"][1:]:
                mask.iloc[pos] = False
    positions = [i for i, keep in enumerate(mask) if keep]
    if y is None:
        retained = None
    elif hasattr(y, "iloc"):
        retained = y.iloc[positions].copy()
    elif hasattr(y, "shape"):
        retained = y[mask.to_numpy()].copy()
    else:
        retained = [y[i] for i in positions]
    return X.iloc[positions].copy(), retained, mask


class LLMDuplicateReviewer(_FrameTransformer):
    """Review bounded similarity candidates, never automatically merge or delete."""

    def __init__(
        self,
        backend=None,
        columns=None,
        exclude_columns=None,
        threshold=0.9,
        max_pairs=25,
        batch_size=5,
        window=5,
    ):
        super().__init__(columns, exclude_columns)
        self.backend, self.threshold, self.max_pairs = backend, threshold, max_pairs
        self.batch_size, self.window = batch_size, window

    def fit(self, X: pd.DataFrame, y=None):
        self._start(X)
        if (
            not self.columns_
            or isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or not 0 < self.threshold <= 1
        ):
            raise ValueError("Similarity needs visible columns and a threshold in (0,1]")
        for value in (self.max_pairs, self.batch_size, self.window):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Candidate, batch and neighbor limits must be positive integers")
        self.columns_ = list(self.columns_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check(X)
        # Sorted-neighborhood blocking bounds comparisons to O(n * columns * window).
        normalized = [[_normalized(X[c].iloc[r]) for c in self.columns_] for r in range(len(X))]
        comparisons, pairs = set(), []
        for col in range(len(self.columns_)):
            ordered = sorted(range(len(X)), key=lambda r: (normalized[r][col], r))
            for i, left in enumerate(ordered):
                for right in ordered[i + 1 : i + 1 + self.window]:
                    key = tuple(sorted((left, right)))
                    if key in comparisons:
                        continue
                    comparisons.add(key)
                    if all(_scalar(X[c].iloc[r]) is None for r in key for c in self.columns_):
                        continue
                    similarity = sum(
                        SequenceMatcher(None, a, b).ratio()
                        for a, b in zip(normalized[left], normalized[right])
                    ) / len(self.columns_)
                    if similarity < self.threshold:
                        continue
                    records = [{c: _scalar(X[c].iloc[r]) for c in self.columns_} for r in key]
                    if any(
                        isinstance(v, str) and len(v) > 500
                        for record in records
                        for v in record.values()
                    ):
                        continue  # Never hide a potentially distinguishing long suffix.
                    pairs.append(
                        {
                            "pair_id": "p" + str(len(pairs)),
                            "left": records[0],
                            "right": records[1],
                            "rows": key,
                            "similarity": similarity,
                        }
                    )
                    if len(pairs) >= self.max_pairs:
                        break
                if len(pairs) >= self.max_pairs:
                    break
            if len(pairs) >= self.max_pairs:
                break
        self.candidate_limit_reached_ = len(pairs) >= self.max_pairs
        reports, backend = [], self.backend
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            if backend is None:
                from .backend import FallbackBackend

                backend = FallbackBackend.from_env()
            response = backend.complete(
                system=PAIR_SYSTEM,
                payload={
                    "operation": "duplicates",
                    "pairs": [
                        {k: v for k, v in pair.items() if k in {"pair_id", "left", "right"}}
                        for pair in batch
                    ],
                },
            )
            judgments = (
                response.get("judgments", [])
                if isinstance(response, dict) and set(response) == {"judgments"}
                else []
            )
            if not isinstance(judgments, list):
                judgments = []
            for pair in batch:
                matches = [
                    j
                    for j in judgments
                    if isinstance(j, dict) and j.get("pair_id") == pair["pair_id"]
                ]
                valid, judgment = False, matches[0] if len(matches) == 1 else {}
                evidence = judgment.get("evidence")
                try:
                    valid = (
                        set(judgment) == {"pair_id", "decision", "reason", "evidence"}
                        and judgment["decision"] in {"same_entity", "different", "uncertain"}
                        and isinstance(judgment["reason"], str)
                        and bool(judgment["reason"].strip())
                        and isinstance(evidence, list)
                        and bool(evidence)
                        and {e["side"] for e in evidence} == {"left", "right"}
                        and all(
                            set(e) == {"side", "column", "value"}
                            and e["column"] in self.columns_
                            and _key(e["value"]) == _key(pair[e["side"]][e["column"]])
                            for e in evidence
                        )
                    )
                except (KeyError, TypeError, ValueError):
                    valid = False
                reports.append(
                    {
                        "pair_id": pair["pair_id"],
                        "left_row": pair["rows"][0],
                        "right_row": pair["rows"][1],
                        "similarity": pair["similarity"],
                        "decision": judgment["decision"] if valid else "unverified",
                        "reason": judgment["reason"]
                        if valid
                        else "Missing, duplicate or invalid pair/evidence reference",
                        "verification": "llm_hypothesis" if valid else "unverified",
                        "action": "report_only",
                    }
                )
        self.report_ = pd.DataFrame(
            reports,
            columns=[
                "pair_id",
                "left_row",
                "right_row",
                "similarity",
                "decision",
                "reason",
                "verification",
                "action",
            ],
        )
        return X.copy(deep=True)
