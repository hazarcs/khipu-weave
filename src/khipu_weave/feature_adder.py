"""LLM-assisted feature addition for tabular datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ._data import _scalar
from ._prompts import FEATURE_DISCOVERY_SYSTEM, FEATURE_SYSTEM_FEW_SHOT
from .backend import BackendError, ChatBackend

REPORT_COLUMNS = ["batch", "row", "feature", "status", "value"]


class LLMFeatureAdder(TransformerMixin, BaseEstimator):
    """Add new columns to a tabular DataFrame using LLM world knowledge.

    fit() sends a sample of rows to the LLM and asks it to decide which
    features can be confidently inferred from the data.
    transform() sends all rows in batches and fills in the feature values.

    Parameters
    ----------
    backend : object, optional
        Inference transport implementing complete(system=..., payload=...) -> dict.
        If omitted, ChatBackend.from_env() is used on the first call.
    batch_size : int
        Number of rows sent to the LLM per request. Defaults to 20.
    exclude_columns : sequence of str, optional
        Columns not sent to the LLM (e.g. target column or identifiers).
    discovery_sample : int
        Number of rows shown to the LLM during fit() for feature discovery.
        Defaults to 50.
    requested_features : sequence of str, optional
        New column names to infer directly, skipping feature discovery.
    n_features : int
        How many features to ask the LLM to suggest. Defaults to 2.
    dataset_description : str
        Optional free-text description of the dataset fed into the discovery
        prompt so the LLM has richer context (e.g. "Car performance dataset
        with engine specs from the 1970s").
    ask_description : bool
        If True, fit() prompts the user to type a dataset description in the
        terminal before calling the LLM. Overrides dataset_description.
        Defaults to False.
    interactive : bool
        If True, fit() prints the LLM's candidate features and prompts the
        user to select which ones to add. Defaults to False.

    Attributes
    ----------
    feature_candidates_ : list of str
        All feature names suggested by the LLM during fit() (before user selection).
    features_to_add_ : list of str
        Feature names that will be added in transform() (after optional user selection).
    feature_reasons_ : dict
        Mapping of feature name to the LLM's reason for choosing it.
    report_ : DataFrame
        Per-row audit trail: batch, row, feature, status, value.
    feature_names_in_ : ndarray
        Column names of the fitted DataFrame.
    n_features_in_ : int
        Number of input columns.
    """

    def __init__(
        self,
        backend=None,
        batch_size: int = 20,
        exclude_columns=None,
        discovery_sample: int = 50,
        requested_features=None,
        n_features: int = 2,
        dataset_description: str = "",
        ask_description: bool = False,
        interactive: bool = False,
    ):
        self.backend = backend
        self.batch_size = batch_size
        self.exclude_columns = exclude_columns
        self.discovery_sample = discovery_sample
        self.requested_features = requested_features
        self.n_features = n_features
        self.dataset_description = dataset_description
        self.ask_description = ask_description
        self.interactive = interactive

    # ------------------------------------------------------------------ helpers

    def _get_backend(self) -> Any:
        if self._backend is None:
            self._backend = ChatBackend.from_env()
        return self._backend

    def _call_model(self, system: str, payload: dict) -> dict:
        return self._get_backend().complete(system=system, payload=payload)

    def _excluded_cols(self) -> list:
        if self.exclude_columns is None:
            return []
        if isinstance(self.exclude_columns, str):
            return [self.exclude_columns]
        return list(self.exclude_columns)

    def _visible(self, X: pd.DataFrame) -> list:
        excluded = set(self._excluded_cols())
        return [c for c in X.columns if c not in excluded]

    def _validate_frame(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame with named columns")
        if X.empty:
            raise ValueError("LLMFeatureAdder requires a non-empty DataFrame")
        if not X.columns.is_unique or not all(isinstance(c, str) for c in X.columns):
            raise ValueError("Column names must be unique strings")

    # ------------------------------------------------------------------ fit

    def fit(self, X: pd.DataFrame, y=None):
        """Prepare requested features or discover new columns from a training sample."""
        self._validate_frame(X)
        self._backend = self.backend

        visible = self._visible(X)
        if not visible:
            raise ValueError("All columns are excluded — nothing to send to the LLM")

        if self.requested_features is None:
            self._discover(X, visible)
        else:
            features = list(self.requested_features)
            if (
                isinstance(self.requested_features, str)
                or not features
                or any(not isinstance(name, str) or not name.strip() for name in features)
                or len(set(features)) != len(features)
                or set(features).intersection(X.columns)
            ):
                raise ValueError("Requested feature names must be unique, nonempty new columns")
            self.features_to_add_ = features
            self.feature_reasons_ = {}

        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.n_features_in_ = len(X.columns)
        self.report_ = pd.DataFrame(columns=REPORT_COLUMNS)
        return self

    def _discover(self, X: pd.DataFrame, visible: list) -> None:
        sample_size = min(int(self.discovery_sample), len(X))
        rows = [{col: _scalar(X[col].iloc[i]) for col in visible} for i in range(sample_size)]

        payload: dict = {
            "existing_columns": visible,
            "rows": rows,
            "n_features": int(self.n_features),
        }
        description = self.dataset_description
        if self.ask_description:
            description = input("Describe your dataset (press Enter to skip): ").strip()
        if description:
            payload["dataset_description"] = description

        response = self._call_model(FEATURE_DISCOVERY_SYSTEM, payload)

        if (
            not isinstance(response, dict)
            or not isinstance(response.get("features"), list)
            or len(response["features"]) == 0
        ):
            raise ValueError(
                'LLM discovery response must be {"features": [{"name": ..., "reason": ...}]}. '
                f"Got: {response!r}"
            )

        # Build full candidate list first
        self.feature_candidates_: list = []
        candidate_reasons: dict = {}
        existing = set(X.columns)
        for item in response["features"]:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if name and name not in existing and name not in self.feature_candidates_:
                self.feature_candidates_.append(name)
                candidate_reasons[name] = str(item.get("reason", ""))

        if not self.feature_candidates_:
            suggested = [
                item.get("name") for item in response["features"] if isinstance(item, dict)
            ]
            raise ValueError(
                f"LLM suggested {suggested!r} but all names are empty or already exist as columns "
                f"{sorted(existing)!r}. Check the discovery prompt."
            )

        if self.interactive:
            print("\nLLM suggests the following features:")
            for i, name in enumerate(self.feature_candidates_):
                print(f"  [{i + 1}] {name} — {candidate_reasons[name]}")
            raw = input(
                "\nEnter the numbers of features to add (comma-separated), or press Enter to use all: "
            ).strip()
            if raw:
                indices = [int(x.strip()) - 1 for x in raw.split(",") if x.strip().isdigit()]
                selected = [
                    self.feature_candidates_[i]
                    for i in indices
                    if 0 <= i < len(self.feature_candidates_)
                ]
            else:
                selected = list(self.feature_candidates_)
            self.features_to_add_ = selected
        else:
            self.features_to_add_ = list(self.feature_candidates_)

        self.feature_reasons_ = {name: candidate_reasons[name] for name in self.features_to_add_}

    # ------------------------------------------------------------------ transform

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fill in LLM-inferred feature values for every row in X."""
        check_is_fitted(self, ["features_to_add_", "feature_names_in_"])
        self._validate_frame(X)

        visible = self._visible(X)
        payload_columns = {column: column for column in visible}
        system = FEATURE_SYSTEM_FEW_SHOT
        if "row" in payload_columns:
            alias = "Input column: row"
            while alias in payload_columns or alias in self.features_to_add_:
                alias += "_"
            payload_columns["row"] = alias
            system += f"\nThe input-only field {alias!r} carries the original 'row' column values."

        result = X.copy()
        for feature in self.features_to_add_:
            result[feature] = None
        feature_positions = {
            feature: result.columns.get_loc(feature) for feature in self.features_to_add_
        }

        report_rows = []
        batch_size = max(1, int(self.batch_size))
        batch_num = 0

        for start in range(0, len(X), batch_size):
            batch_num += 1
            end = min(start + batch_size, len(X))
            batch_len = end - start

            # row index inside the batch is zero-based (matches LLM response)
            rows = [
                {
                    "row": i,
                    **{
                        field: _scalar(X[column].iloc[start + i])
                        for column, field in payload_columns.items()
                    },
                }
                for i in range(batch_len)
            ]
            payload = {
                "requested_features": self.features_to_add_,
                "rows": rows,
            }

            try:
                response = self._call_model(system, payload)
            except BackendError:
                for i in range(batch_len):
                    for feature in self.features_to_add_:
                        report_rows.append(
                            {
                                "batch": batch_num,
                                "row": start + i,
                                "feature": feature,
                                "status": "error",
                                "value": None,
                            }
                        )
                continue

            if not isinstance(response, dict) or not isinstance(response.get("features"), list):
                for i in range(batch_len):
                    for feature in self.features_to_add_:
                        report_rows.append(
                            {
                                "batch": batch_num,
                                "row": start + i,
                                "feature": feature,
                                "status": "invalid_response",
                                "value": None,
                            }
                        )
                continue

            for item in response["features"]:
                if not isinstance(item, dict) or "row" not in item:
                    continue
                row_in_batch = item["row"]
                if not isinstance(row_in_batch, int) or not (0 <= row_in_batch < batch_len):
                    continue
                df_idx = start + row_in_batch
                for feature in self.features_to_add_:
                    if feature not in item:
                        continue
                    value = item[feature]
                    result.iat[df_idx, feature_positions[feature]] = value
                    report_rows.append(
                        {
                            "batch": batch_num,
                            "row": df_idx,
                            "feature": feature,
                            "status": "null" if value is None else "added",
                            "value": value,
                        }
                    )

        self.report_ = pd.DataFrame(report_rows, columns=REPORT_COLUMNS)
        return result

    # ------------------------------------------------------------------ sklearn API

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return np.asarray(list(self.feature_names_in_) + self.features_to_add_, dtype=object)
