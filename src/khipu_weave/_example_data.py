"""Load optional example datasets from their providers when requested."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

_BOOKS_DATASET = "sootersaalu/amazon-top-50-bestselling-books-2009-2019/versions/1"
_BOOKS_FILENAME = "bestsellers with categories.csv"
_AUTO_MPG_CSV = "https://archive.ics.uci.edu/static/public/9/data.csv"


def books_csv_path(path: Path | None = None) -> Path:
    """Use a supplied CSV or fetch the original Books CSV into KaggleHub's cache."""
    if path is not None:
        return Path(path)

    try:
        import kagglehub
    except ModuleNotFoundError as error:
        if error.name != "kagglehub":
            raise
        raise RuntimeError(
            "The Books example needs KaggleHub. From the repository root, "
            "run `python -m pip install '.[datasets]'` or supply a local CSV."
        ) from error

    return Path(kagglehub.dataset_download(_BOOKS_DATASET, path=_BOOKS_FILENAME))


def read_auto_mpg(path: Path | None = None, **read_csv_options: Any) -> pd.DataFrame:
    """Load Auto MPG from UCI or use a supplied CSV."""
    if path is not None:
        return pd.read_csv(path, **read_csv_options)

    return pd.read_csv(_AUTO_MPG_CSV, **read_csv_options).drop(columns="car_name", errors="ignore")
