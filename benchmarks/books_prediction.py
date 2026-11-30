"""Compare book genre predictions on a shared stratified train/test split."""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Optional

import pandas as pd
from dotenv import dotenv_values
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from khipu_weave.augmentation import LLMSyntheticExampleAugmenter
from khipu_weave.backend import BackendError, ChatBackend
from khipu_weave.cleaning import LLMDataCleaner
from khipu_weave.feature_adder import LLMFeatureAdder
from khipu_weave.quality import ColumnProfiler, MissingValueNormalizer, TextCleaner

TARGET = "Genre"
CLASSES = ["Fiction", "Non Fiction"]
TEXT_COLUMNS = ["Name", "Author"]
NUMERIC_COLUMNS = ["User Rating", "Reviews", "Price", "Year"]
SOURCE_COLUMNS = [*TEXT_COLUMNS, *NUMERIC_COLUMNS, TARGET]
SPLIT_SETTINGS = {"test_size": 0.33, "random_state": 42}
FOREST_SEED = 1235
CACHE_VERSION = 1
RATE_LIMIT_DELAYS = (30, 60)
MODEL_SETTINGS = (
    "base_url",
    "model",
    "temperature",
    "max_tokens",
    "json_mode",
    "api_format",
    "token_parameter",
    "system_role",
    "api_version",
)


@dataclass
class BooksPrediction:
    scores: pd.DataFrame
    predictions: pd.DataFrame
    reports: dict[str, pd.DataFrame]
    confusion_matrices: dict[str, pd.DataFrame]


def _encode(value, *, ordered=False) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=not ordered, allow_nan=False)


def _digest(value, *, ordered=False) -> str:
    return hashlib.sha256(_encode(value, ordered=ordered).encode("utf-8")).hexdigest()


def _write_json(path: Path, value, *, ordered=False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        draft = Path(temporary.name)
        try:
            temporary.write(_encode(value, ordered=ordered) + "\n")
            temporary.close()
            draft.replace(path)
        finally:
            draft.unlink(missing_ok=True)


def _table(frame: pd.DataFrame) -> dict:
    return frame.astype(object).where(frame.notna(), None).to_dict(orient="split")


def _model_settings(dotenv_path: Path, backend) -> dict:
    if backend is None:
        config = dotenv_values(dotenv_path)
        keys = [f"LLM_{field.upper()}" for field in MODEL_SETTINGS]
        return {key: os.environ.get(key, config.get(key)) for key in keys}
    settings = {"backend_type": f"{type(backend).__module__}.{type(backend).__qualname__}"}
    fields = MODEL_SETTINGS if isinstance(backend, ChatBackend) else ("model",)
    settings.update({field: getattr(backend, field, None) for field in fields})
    return settings


class _Preparation:
    def __init__(self, cache_dir, split_key, dotenv_path, backend, max_requests, max_rpm):
        self.cache_dir = cache_dir
        self.dotenv_path = dotenv_path
        self.max_requests = max_requests
        self.max_rpm = max_rpm
        self.backend = self._paced_backend(backend) if isinstance(backend, ChatBackend) else backend
        self.requests = 0
        self.request_dir = None
        self.experiment = {
            "cache_version": CACHE_VERSION,
            "split": split_key,
            "model_settings": _digest(_model_settings(dotenv_path, backend)),
        }

    def _paced_backend(self, backend: ChatBackend) -> ChatBackend:
        return replace(
            backend,
            max_retries=0,
            requests_per_minute=min(self.max_rpm, backend.requests_per_minute or self.max_rpm),
        )

    def _request(self, *, system: str, payload: dict) -> dict:
        if self.requests >= self.max_requests:
            raise RuntimeError(
                "Books prediction request budget exhausted. Completed stages are cached."
            )
        if self.backend is None:
            self.backend = self._paced_backend(ChatBackend.from_env(str(self.dotenv_path)))
        for fallback in (*RATE_LIMIT_DELAYS, None):
            self.requests += 1
            try:
                return self.backend.complete(system=system, payload=payload)
            except BackendError as error:
                if error.status_code != 429:
                    raise
                delay = error.retry_after if error.retry_after is not None else fallback
                if (
                    fallback is None
                    or delay > RATE_LIMIT_DELAYS[-1]
                    or self.requests >= self.max_requests
                ):
                    raise RuntimeError(
                        "The provider returned HTTP 429. Check your quota and request budget, "
                        "then retry this cell after the limit resets. Saved responses will be reused."
                    ) from error
                sleep(delay)

    def complete(self, *, system: str, payload: dict) -> dict:
        path = self.request_dir / (_digest([system, payload], ordered=True) + ".json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        response = self._request(system=system, payload=payload)
        _write_json(path, response, ordered=True)
        return response

    def stage(
        self, name, settings, inputs, prepare, *, allow_live
    ) -> Optional[tuple[pd.DataFrame, ...]]:
        inputs = [_table(frame) for frame in inputs]
        provenance = {**self.experiment, "settings": settings, "inputs": _digest(inputs)}
        key = _digest(provenance)
        path = self.cache_dir / name / (key + ".json")
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
        elif allow_live:
            self.request_dir = self.cache_dir / "requests" / name / key
            try:
                saved = {"provenance": provenance, "tables": [_table(frame) for frame in prepare()]}
            finally:
                self.request_dir = None
            _write_json(path, saved)
        else:
            return None
        if saved["provenance"] != provenance:
            raise ValueError(f"Cached books prediction stage has mismatched settings: {path}")
        return tuple(pd.DataFrame(**table) for table in saved["tables"])


def _split(dataset: Path, cache_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    data = dataset.read_bytes()
    source = pd.read_csv(io.BytesIO(data), keep_default_na=False, na_values=[""])
    if list(source.columns) != SOURCE_COLUMNS or set(source[TARGET]) != set(CLASSES):
        raise ValueError("Use the Amazon books table with its original columns and Genre labels")
    split_key = _digest({"dataset": hashlib.sha256(data).hexdigest(), **SPLIT_SETTINGS})
    path = cache_dir / "splits" / (split_key + ".json")
    if path.exists():
        ids = json.loads(path.read_text(encoding="utf-8"))
    else:
        train, test = train_test_split(source.index, stratify=source[TARGET], **SPLIT_SETTINGS)
        ids = {"train": train.tolist(), "test": test.tolist()}
        _write_json(path, ids)
    return source.loc[ids["train"]], source.loc[ids["test"]], split_key


def _clean(train, test, backend, batch_size):
    protected = [TARGET]
    cleaner = LLMDataCleaner(
        backend=backend, exclude_columns=protected, batch_size=batch_size, verify_issues=True
    ).fit(train)
    markers = {
        column: spec["missing_values"]
        for column, spec in cleaner.schema_.items()
        if "missing_values" in spec
    }
    normalizer = MissingValueNormalizer(markers=markers, exclude_columns=protected).fit(train)
    train = cleaner.transform(normalizer.transform(train))
    test = cleaner.transform(normalizer.transform(test))
    roles = ColumnProfiler(schema=cleaner.schema_, exclude_columns=protected).fit(train).roles_
    text = TextCleaner(roles=roles, exclude_columns=protected).fit(train)
    return text.transform(train), text.transform(test)


def _augment(train, backend, n_synthetic):
    schema = {
        "User Rating": {"type": "number", "minimum": 0, "maximum": 5},
        "Reviews": {"type": "integer", "minimum": 0},
        "Price": {"type": "number", "minimum": 0},
        "Year": {"type": "integer", "minimum": 1900, "maximum": 2100},
        TARGET: {"type": "string", "categories": sorted(train[TARGET].unique().tolist())},
    }
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        schema=schema,
        n_synthetic=n_synthetic,
        samples_per_request=5,
        context_rows=30,
        exclude_columns=TEXT_COLUMNS,
        target_column=TARGET,
        random_state=SPLIT_SETTINGS["random_state"],
    )
    augmented = augmenter.fit_transform(train)
    augmented.index = [*train.index, *range(-1, -n_synthetic - 1, -1)]
    return (augmented,)


def _add_features(train, test, backend, batch_size, *, requested_features=None):
    excluded = [TARGET]
    if requested_features is not None:
        excluded = [column for column in train if column not in TEXT_COLUMNS]
    adder = LLMFeatureAdder(
        backend=backend,
        batch_size=batch_size,
        exclude_columns=excluded,
        requested_features=requested_features,
    ).fit(train)
    outputs = []
    for frame in (train, test):
        featured = adder.transform(frame)
        report = adder.report_
        expected = len(frame) * len(adder.features_to_add_)
        if (
            len(report) != expected
            or report[["row", "feature"]].duplicated().any()
            or not report["status"].isin(["added", "null"]).all()
        ):
            raise ValueError("Feature generation did not return one value per feature and row.")
        outputs.append(featured)
    return tuple(outputs)


def _encode_inputs(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, ColumnTransformer]:
    train, test = (frame.drop(columns=TARGET).copy() for frame in (train, test))
    numeric = list(NUMERIC_COLUMNS)
    for column in train.columns.difference([*TEXT_COLUMNS, *NUMERIC_COLUMNS]):
        observed = train[column].dropna()
        if len(observed) and not observed.map(lambda value: isinstance(value, str)).any():
            numeric.append(column)
    categorical = [column for column in train if column not in numeric]
    for frame in (train, test):
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
        for column in categorical:
            frame[column] = frame[column].fillna("").astype(str)
    encoder = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", SimpleImputer(strategy="median"), numeric),
        ],
        sparse_threshold=0,
    )
    return train, test, encoder


PREPARED_VARIANTS = ("Cleaning only", "Examples only", "Features only", "All combined")
EXTRA_FEATURE = "First Publication Year"
EXTRA_VARIANT = "Features + publication year"
THIRD_VARIANT = "Features + publication year + author birth year"
ADDITIONAL_FEATURES = {
    EXTRA_VARIANT: ("Features only", EXTRA_FEATURE),
    THIRD_VARIANT: (EXTRA_VARIANT, "First Author Birth Year"),
}


class BooksPredictionRun:
    """Prepare variants separately and score saved datasets on the shared split."""

    def __init__(
        self,
        dataset: Path,
        cache_dir: Path,
        *,
        dotenv_path: Path = Path(".env"),
        allow_live: bool = False,
        backend=None,
        batch_size: int = 20,
        n_synthetic: int = 20,
        max_requests: int = 150,
        max_rpm: int = 15,
    ):
        if any(type(n) is not int or n < 1 for n in (batch_size, n_synthetic, max_requests)):
            raise ValueError(
                "Batch size, synthetic row count, and request budget must be positive integers"
            )
        if type(max_rpm) is not int or not 1 <= max_rpm <= 15:
            raise ValueError("max_rpm must be an integer in 1..15")
        self.train, self.test, split_key = _split(dataset, cache_dir)
        self.cache = _Preparation(cache_dir, split_key, dotenv_path, backend, max_requests, max_rpm)
        self.batch_size, self.n_synthetic = batch_size, n_synthetic
        self.allow_live = allow_live

    def _variant(self, name: str, *, allow_live: bool) -> Optional[tuple[pd.DataFrame, ...]]:
        if name in ADDITIONAL_FEATURES:
            previous, feature = ADDITIONAL_FEATURES[name]
            featured = self._variant(previous, allow_live=False)
            return self._extra_feature(featured, feature=feature, allow_live=allow_live)

        train, test, cache = self.train, self.test, self.cache
        batched = {"batch_size": self.batch_size}
        synthetic = {"n_synthetic": self.n_synthetic}

        def augment(training, stage_name):
            return cache.stage(
                stage_name,
                synthetic,
                (training,),
                lambda: _augment(training, cache, self.n_synthetic),
                allow_live=allow_live,
            )

        def features(training, held_out, stage_name):
            return cache.stage(
                stage_name,
                batched,
                (training, held_out),
                lambda: _add_features(training, held_out, cache, self.batch_size),
                allow_live=allow_live,
            )

        if name == "Examples only":
            augmented = augment(train, "augmented")
            return (augmented[0], test) if augmented is not None else None
        if name == "Features only":
            return features(train, test, "featured")
        cleaned = cache.stage(
            "cleaned",
            batched,
            (train, test),
            lambda: _clean(train, test, cache, self.batch_size),
            allow_live=allow_live,
        )
        if name == "Cleaning only" or cleaned is None:
            return cleaned
        augmented = augment(cleaned[0], "cleaned_augmented")
        return features(augmented[0], cleaned[1], "combined") if augmented is not None else None

    def prepare(self, name: str) -> str:
        if name not in PREPARED_VARIANTS and name not in ADDITIONAL_FEATURES:
            raise ValueError(f"Unknown preparation variant: {name}")
        pair = self._variant(name, allow_live=self.allow_live)
        return f"{name}: " + ("Ready" if pair is not None else "Missing prepared data")

    def score(self) -> BooksPrediction:
        variants = {"Baseline": (self.train, self.test)}
        variants.update({name: self._variant(name, allow_live=False) for name in PREPARED_VARIANTS})
        for name, (previous, feature) in ADDITIONAL_FEATURES.items():
            extra = self._extra_feature(variants.get(previous), feature=feature)
            if extra is not None:
                variants[name] = extra
        return _score(self.test[TARGET], variants)

    def _extra_feature(self, featured, *, feature=EXTRA_FEATURE, allow_live=False):
        if featured is None:
            return None
        return self.cache.stage(
            "extra_feature",
            {"batch_size": self.batch_size, "feature": feature},
            featured,
            lambda: _add_features(
                *featured, self.cache, self.batch_size, requested_features=[feature]
            ),
            allow_live=allow_live,
        )

    def compare_extra_feature(self) -> BooksPrediction:
        """Compare the same rows with one additional feature and the saved features."""
        featured = self._variant("Features only", allow_live=False)
        if featured is None:
            raise ValueError("This comparison needs the cached Features only tables.")
        extra = self._extra_feature(featured, allow_live=self.allow_live)
        return _score(self.test[TARGET], {"Features only": featured, EXTRA_VARIANT: extra})


def run_books_prediction(
    dataset: Path,
    cache_dir: Path,
    *,
    dotenv_path: Path = Path(".env"),
    allow_live: bool = False,
    backend=None,
    batch_size: int = 20,
    n_synthetic: int = 20,
    max_requests: int = 150,
) -> BooksPrediction:
    """Prepare all variants and score them in a single call."""
    run = BooksPredictionRun(
        dataset,
        cache_dir,
        dotenv_path=dotenv_path,
        allow_live=allow_live,
        backend=backend,
        batch_size=batch_size,
        n_synthetic=n_synthetic,
        max_requests=max_requests,
    )
    if allow_live:
        for name in PREPARED_VARIANTS:
            run.prepare(name)
    return run.score()


def _score(actual, variants) -> BooksPrediction:
    scores, reports, matrices = {}, {}, {}
    predictions = actual.rename("Actual").to_frame()
    predictions.index.name = "Source row"
    for name, pair in variants.items():
        score = {"Status": "Missing prepared data", "Test rows": len(actual)}
        scores[name] = score
        if pair is None:
            continue
        train, test = pair
        pd.testing.assert_series_equal(test[TARGET], actual, check_names=False)
        X_train, X_test, encoder = _encode_inputs(train, test)
        forest = make_pipeline(encoder, RandomForestClassifier(random_state=FOREST_SEED))
        predicted = forest.fit(X_train, train[TARGET]).predict(X_test)
        predictions[name] = predicted
        report = classification_report(
            actual, predicted, labels=CLASSES, output_dict=True, zero_division=0
        )
        reports[name] = pd.DataFrame(report).T
        matrices[name] = pd.DataFrame(
            confusion_matrix(actual, predicted, labels=CLASSES),
            index=pd.Index(CLASSES, name="Actual"),
            columns=pd.Index(CLASSES, name="Predicted"),
        )
        score.update(
            {
                "Status": "Scored",
                "Training rows": len(train),
                "Synthetic training rows": int((train.index < 0).sum()),
                "Accuracy": report["accuracy"],
                "Fiction F1": report["Fiction"]["f1-score"],
                "Macro F1": report["macro avg"]["f1-score"],
            }
        )
    table = pd.DataFrame.from_dict(scores, orient="index").rename_axis("Variant")
    return BooksPrediction(table, predictions, reports, matrices)
