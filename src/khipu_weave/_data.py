"""Shared scalar serialization and finding columns, independent of estimators."""

from __future__ import annotations

import json
import math
from datetime import datetime
from numbers import Integral, Real
from typing import Any

import pandas as pd

REPORT_COLUMNS = [
    "operation",
    "row_position",
    "row_index",
    "column",
    "original",
    "proposed",
    "status",
    "reason",
    "evidence",
    "verification",
    "engine",
]


def _scalar(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    if hasattr(value, "item"):
        return _scalar(value.item())
    raise ValueError(
        "Cells must contain scalar strings, numbers, dates, booleans or missing values"
    )


def _key(value: Any) -> str:
    return json.dumps(_scalar(value), sort_keys=True, allow_nan=False)
