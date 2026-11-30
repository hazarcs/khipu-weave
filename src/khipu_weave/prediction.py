"""Build tabular prediction pipelines with optional LLM preprocessing."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

from .augmentation import LLMSyntheticExampleAugmenter
from .cleaning import LLMDataCleaner
from .feature_adder import LLMFeatureAdder

NUMERIC_KINDS = {"integer", "floating", "mixed-integer-float", "decimal"}


class _NormalizeColumns(TransformerMixin, BaseEstimator):
    """Freeze column types from training data before imputation and encoding."""

    @staticmethod
    def _validate_frame(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame with named columns")
        if not X.columns.is_unique or not all(isinstance(column, str) for column in X.columns):
            raise ValueError("Column names must be unique strings")
        if len(X.columns) == 0:
            raise ValueError("Prediction requires at least one input column")

    def _numbers(self, X: pd.DataFrame) -> pd.DataFrame:
        numbers = X[self.numeric_columns_].apply(pd.to_numeric, errors="coerce").astype(float)
        return numbers.replace([np.inf, -np.inf], np.nan)

    def fit(self, X: pd.DataFrame, y=None) -> _NormalizeColumns:
        self._validate_frame(X)
        self.feature_names_in_ = X.columns.to_numpy(dtype=object, copy=True)
        self.n_features_in_ = len(self.feature_names_in_)
        self.numeric_columns_ = [
            column
            for column in self.feature_names_in_
            if pd.api.types.infer_dtype(X[column], skipna=True) in NUMERIC_KINDS
        ]
        numbers = self._numbers(X)
        self.empty_numeric_columns_ = numbers.columns[numbers.isna().all()].tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "empty_numeric_columns_")
        self._validate_frame(X)
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("Input columns and order must match fitted data")

        numbers = self._numbers(X)
        for column in self.empty_numeric_columns_:
            numbers[column] = numbers[column].fillna(0.0)

        categories = X.drop(columns=self.numeric_columns_).astype("string").astype(object)
        # OneHotEncoder can encode missing values as a category alongside strings.
        categories = categories.where(categories.notna(), np.nan)
        return pd.concat([numbers, categories], axis=1).loc[:, self.feature_names_in_]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "feature_names_in_")
        if input_features is not None and list(input_features) != list(self.feature_names_in_):
            raise ValueError("Feature names must match fitted columns")
        return self.feature_names_in_.copy()


class _TrainingSampler(BaseEstimator):
    """Expose only the sampler interface so inference skips augmentation."""

    def __init__(self, augmenter: LLMSyntheticExampleAugmenter):
        self.augmenter = augmenter

    def fit_resample(self, X: pd.DataFrame, y):
        resampled = self.augmenter.fit_resample(X, y)
        self.feature_names_in_ = self.augmenter.feature_names_in_
        self.n_features_in_ = self.augmenter.n_features_in_
        return resampled


def make_prediction_pipeline(
    *,
    task: str,
    cleaner: Optional[LLMDataCleaner] = None,
    feature_adder: Optional[LLMFeatureAdder] = None,
    augmenter: Optional[LLMSyntheticExampleAugmenter] = None,
    random_state: int = 42,
) -> Pipeline:
    """Build a classifier or regressor for a named DataFrame and a separate target.

    ``task`` is ``"classification"`` or ``"regression"``. Supply configured LLM
    estimators to enable cleaning, feature addition, and synthetic sampling in
    that order. Cleaning and feature addition also run during prediction.
    Sampling requires the ``sampling`` extra and runs during fitting only.

    The final stages learn numeric medians and one-hot categories from the
    resulting training rows, then fit the corresponding random forest.
    """
    if task == "classification":
        model = RandomForestClassifier(random_state=random_state)
    elif task == "regression":
        model = RandomForestRegressor(random_state=random_state)
    else:
        raise ValueError("task must be 'classification' or 'regression'")

    pipeline_class = Pipeline
    steps = []
    if cleaner is not None:
        steps.append(("clean", cleaner))
    if feature_adder is not None:
        steps.append(("add_features", feature_adder))
    if augmenter is not None:
        try:
            from imblearn.pipeline import Pipeline as SamplingPipeline
        except ImportError as error:
            raise ImportError(
                "Synthetic sampling requires imbalanced-learn. Install khipu-weave[sampling]."
            ) from error
        pipeline_class = SamplingPipeline
        steps.append(("augment", _TrainingSampler(augmenter)))

    preprocess = ColumnTransformer(
        [
            (
                "numeric",
                SimpleImputer(strategy="median"),
                make_column_selector(dtype_include=float),
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                make_column_selector(dtype_include=object),
            ),
        ]
    )
    steps.extend([("normalize", _NormalizeColumns()), ("preprocess", preprocess), ("model", model)])
    return pipeline_class(steps)
