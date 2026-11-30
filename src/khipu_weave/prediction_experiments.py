"""Compare cumulative tabular model variants using a fixed data split."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .augmentation import LLMSyntheticExampleAugmenter
from .backend import BackendError
from .cleaning import LLMDataCleaner
from .feature_adder import LLMFeatureAdder
from .prediction import make_prediction_pipeline
from .prediction_cache import CacheMissError, PredictionCache


@dataclass
class PredictionExperiments:
    """Predictions and fitted models indexed by the variant names in `runs`.

    Each model accepts the prepared feature columns for its own variant.
    """

    predictions: dict[str, np.ndarray]
    pipelines: dict[str, Pipeline]
    runs: pd.DataFrame


def _estimator_settings(estimator, params: dict) -> dict:
    estimator_type = type(estimator)
    random_state = params.get("random_state")
    if isinstance(random_state, np.random.RandomState):
        generator, keys, position, has_gaussian, cached_gaussian = random_state.get_state()
        params = {
            **params,
            "random_state": (generator, keys.tolist(), position, has_gaussian, cached_gaussian),
        }
    return {
        "estimator": f"{estimator_type.__module__}.{estimator_type.__qualname__}",
        "params": params,
    }


def _valid_discovery_response(columns: pd.Index, response, target_key: Optional[str]) -> bool:
    features = response.get("features") if isinstance(response, dict) else None
    if not isinstance(features, list):
        return False
    existing = set(columns)
    return any(
        name and name not in existing and name.casefold() != target_key
        for name in (
            str(item.get("name", "")).strip() for item in features if isinstance(item, dict)
        )
    )


def _valid_feature_response(payload: dict, response) -> bool:
    features = response.get("features") if isinstance(response, dict) else None
    size = len(payload["rows"])
    if not isinstance(features, list) or len(features) != size:
        return False
    requested = payload["requested_features"]
    positions = [
        item["row"]
        for item in features
        if isinstance(item, dict)
        and type(item.get("row")) is int
        and 0 <= item["row"] < size
        and all(name in item for name in requested)
    ]
    return len(positions) == size and len(set(positions)) == size


class _FeatureBatchBackend:
    """Recover incomplete feature batches through the same cache and rate limiter."""

    def __init__(self, backend):
        self.backend = backend

    def complete(self, *, system: str, payload: dict) -> dict:
        rows = payload["rows"]
        (feature,) = payload["requested_features"]
        try:
            response = self.backend.complete(system=system, payload=payload)
        except CacheMissError:
            if len(rows) <= 1:
                raise
        except BackendError as error:
            if len(rows) <= 1 or error.reason_code not in {"invalid_output", "output_limit"}:
                raise RuntimeError(f"Feature generation failed for {feature!r}: {error}") from error
        else:
            if _valid_feature_response(payload, response):
                return response
            if len(rows) <= 1:
                raise ValueError(f"Feature {feature!r} did not return a usable value for a row.")

        midpoint = len(rows) // 2
        recovered = []
        for offset, batch in ((0, rows[:midpoint]), (midpoint, rows[midpoint:])):
            request = {**payload, "rows": [{**row, "row": i} for i, row in enumerate(batch)]}
            result = self.complete(system=system, payload=request)
            recovered.extend({**item, "row": offset + item["row"]} for item in result["features"])
        return {"features": recovered}


def _feature_values(adder: LLMFeatureAdder, X: pd.DataFrame, name: str) -> pd.DataFrame:
    featured = adder.transform(X)
    report = adder.report_
    if (
        len(report) != len(X)
        or report["row"].duplicated().any()
        or not report["status"].isin(["added", "null", "error"]).all()
    ):
        raise ValueError(f"Feature {name!r} did not return one value per feature and row.")
    return featured[[name]]


def _resample(
    augmenter: LLMSyntheticExampleAugmenter, X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    try:
        from imblearn.pipeline import Pipeline as SamplingPipeline
    except ImportError as error:
        raise ImportError(
            "Synthetic sampling requires imbalanced-learn. Install khipu-weave[sampling]."
        ) from error

    return SamplingPipeline([("augment", augmenter)]).fit_resample(X, y)


def run_prediction_experiments(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train,
    *,
    task: str,
    cleaner: Optional[LLMDataCleaner] = None,
    feature_adder: Optional[LLMFeatureAdder] = None,
    augmenter: Optional[LLMSyntheticExampleAugmenter] = None,
    synthetic_score_step: Optional[int] = None,
    random_state: int = 42,
    cache: Optional[PredictionCache] = None,
) -> PredictionExperiments:
    """Fit the baseline, then one variant per enabled stage on the same split.

    Cleaning and discovery fit on training predictors. Each added feature uses
    the same cleaned inputs, while its model receives all features added so
    far. Synthetic augmentation fits on the final training table and labels.
    Set synthetic_score_step to score growing prefixes of the same synthetic
    rows, including the final count. The first augmented score reports the
    requests needed to generate the full set.
    """
    if synthetic_score_step is not None and (
        isinstance(synthetic_score_step, bool)
        or not isinstance(synthetic_score_step, Integral)
        or synthetic_score_step < 1
    ):
        raise ValueError("synthetic_score_step must be a positive integer or None")

    cache = cache if cache is not None else PredictionCache()
    predictions: dict[str, np.ndarray] = {}
    pipelines: dict[str, Pipeline] = {}
    runs = []

    def request_counts() -> tuple[int, int]:
        return cache.api_requests, cache.response_hits

    def score(
        name: str,
        train: pd.DataFrame,
        test: pd.DataFrame,
        *,
        labels=y_train,
        added_feature: Optional[str] = None,
        feature_count: int = 0,
        synthetic_rows: int = 0,
        request_start: Optional[tuple[int, int]] = None,
        prepared_hit: bool = False,
    ) -> None:
        pipeline = make_prediction_pipeline(task=task, random_state=random_state)
        pipelines[name] = pipeline.fit(train, labels)
        predictions[name] = pipeline.predict(test)
        requests_before, hits_before = request_start or request_counts()
        runs.append(
            {
                "Variant": name,
                "Added feature": added_feature,
                "Feature count": feature_count,
                "Synthetic rows": synthetic_rows,
                "API requests": cache.api_requests - requests_before,
                "Response cache hits": cache.response_hits - hits_before,
                "Prepared cache hit": prepared_hit,
            }
        )

    score("Baseline", X_train, X_test)
    base_train, base_test = X_train, X_test
    if cleaner is not None:
        started = request_counts()
        settings = cleaner.get_params(deep=False)
        backend = cache.wrap(settings.pop("backend"))

        def clean() -> dict[str, pd.DataFrame]:
            fitted = type(cleaner)(**settings, backend=backend).fit(X_train)
            return {"train": fitted.transform(X_train), "test": fitted.transform(X_test)}

        prepared, hit = cache.prepare(
            "cleaning",
            {"train": X_train, "test": X_test},
            _estimator_settings(cleaner, settings),
            clean,
            backend=backend,
        )
        base_train, base_test = prepared["train"], prepared["test"]
        score("Cleaned", base_train, base_test, request_start=started, prepared_hit=hit)

    train, test = base_train, base_test
    feature_count = 0
    if feature_adder is not None:
        started = request_counts()
        settings = feature_adder.get_params(deep=False)
        source = settings.pop("backend")
        target_name = getattr(y_train, "name", None)
        target_key = target_name.strip().casefold() if isinstance(target_name, str) else None
        discovery_backend = cache.wrap(
            source,
            validate_response=lambda _, response: _valid_discovery_response(
                base_train.columns, response, target_key
            ),
        )
        discovery = type(feature_adder)(**settings, backend=discovery_backend).fit(base_train)
        candidates = dict.fromkeys(discovery.features_to_add_)
        features = [name for name in candidates if name.strip().casefold() != target_key]
        if feature_adder.requested_features is not None and len(features) < len(candidates):
            raise ValueError(
                f"The requested features include the prediction target {target_name!r}."
            )
        if candidates and not features:
            raise ValueError(
                f"No usable feature remained after excluding the prediction target {target_name!r}. "
                "Try feature discovery again or supply a list of other requested features."
            )
        backend = cache.wrap(source, validate_response=_valid_feature_response)
        feature_backend = _FeatureBatchBackend(backend)
        value_settings = {
            "batch_size": feature_adder.batch_size,
            "exclude_columns": feature_adder.exclude_columns,
        }
        has_row_predictor = "row" in feature_adder._visible(base_train)
        for feature_count, feature in enumerate(features, 1):
            params = {**value_settings, "requested_features": [feature]}
            prepared_settings = _estimator_settings(feature_adder, params)
            if has_row_predictor:
                # Older cache entries may have treated the predictor as the batch index.
                prepared_settings["preserves_source_row"] = True

            def add_feature() -> dict[str, pd.DataFrame]:
                fitted = type(feature_adder)(**params, backend=feature_backend).fit(base_train)
                return {
                    "train": _feature_values(fitted, base_train, feature),
                    "test": _feature_values(fitted, base_test, feature),
                }

            prepared, hit = cache.prepare(
                "feature",
                {"train": base_train, "test": base_test},
                prepared_settings,
                add_feature,
                backend=backend,
            )
            train = pd.concat([train, prepared["train"]], axis=1)
            test = pd.concat([test, prepared["test"]], axis=1)
            suffix = "feature" if feature_count == 1 else "features"
            score(
                f"{feature_count} added {suffix}",
                train,
                test,
                added_feature=feature,
                feature_count=feature_count,
                request_start=started,
                prepared_hit=hit,
            )
            started = request_counts()

    if augmenter is not None:
        started = request_counts()
        settings = augmenter.get_params(deep=False)
        backend = cache.wrap(settings.pop("backend"))
        if isinstance(settings["random_state"], np.random.RandomState):
            settings["random_state"] = deepcopy(settings["random_state"])
        labels = y_train if isinstance(y_train, pd.Series) else pd.Series(y_train)
        label_frame = labels.to_frame(name="target")
        interrupted = False

        def augment() -> dict[str, pd.DataFrame]:
            nonlocal interrupted
            sampler = type(augmenter)(**settings, backend=backend)
            X_augmented, y_augmented = _resample(sampler, train, labels)
            interrupted = sampler.report_["status"].eq("interrupted").any()
            return {"train": X_augmented, "labels": y_augmented.to_frame(name="target")}

        prepared, hit = cache.prepare(
            "augmentation",
            {"train": train, "labels": label_frame},
            {**_estimator_settings(augmenter, settings), "target_name": labels.name},
            augment,
            backend=backend,
            cache_when=lambda _: not interrupted,
        )
        augmented_train = prepared["train"]
        augmented_labels = prepared["labels"]["target"]
        total_synthetic = len(augmented_train) - len(train)
        checkpoints = []
        if synthetic_score_step is not None:
            checkpoints.extend(range(synthetic_score_step, total_synthetic, synthetic_score_step))
        checkpoints.append(total_synthetic)

        for count in checkpoints:
            end = len(train) + count
            name = (
                "With synthetic examples"
                if synthetic_score_step is None
                else f"With {count} synthetic rows"
            )
            score(
                name,
                augmented_train.iloc[:end],
                test,
                labels=augmented_labels.iloc[:end],
                feature_count=feature_count,
                synthetic_rows=count,
                request_start=started,
                prepared_hit=hit,
            )
            started = request_counts()

    return PredictionExperiments(predictions, pipelines, pd.DataFrame(runs).set_index("Variant"))
