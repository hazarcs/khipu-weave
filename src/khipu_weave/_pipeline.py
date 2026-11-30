"""Scikit-learn pipeline factory with optional resampling support."""

from __future__ import annotations

import re

from sklearn.base import BaseEstimator
from sklearn.pipeline import make_pipeline as _make_sklearn_pipeline

from .augmentation import LLMSyntheticExampleAugmenter


class _AugmenterSampler(BaseEstimator):
    """Expose augmentation only as a sampler, so prediction never generates rows."""

    def __init__(self, augmenter):
        self.augmenter = augmenter

    def fit_resample(self, X, y):
        return self.augmenter.fit_resample(X, y)

    def __getattr__(self, name):
        if name in {"augmenter", "fit", "fit_transform", "transform"}:
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "augmenter"), name)


def _pipeline_step_name(estimator) -> str:
    name = type(estimator).__name__
    name = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_").lower()


def make_pipeline(*steps, memory=None, verbose=False):
    """Create a scikit-learn pipeline, using imbalanced-learn for samplers.

    Pass estimators in order, ending with a predictor. If a step implements
    ``fit_resample`` (including :class:`LLMSyntheticExampleAugmenter`), the
    optional imbalanced-learn pipeline is selected automatically. The LLM
    augmenter is wrapped as a sampler so its row-generating ``transform`` is
    never called on validation or prediction data.

    Install sampler support with ``pip install khipu-weave[sampling]``.
    Pipelines without samplers use scikit-learn directly.
    """
    if not steps:
        raise TypeError("make_pipeline requires at least one estimator")

    sampler_positions = [
        index
        for index, estimator in enumerate(steps)
        if callable(getattr(estimator, "fit_resample", None))
    ]
    if not sampler_positions:
        return _make_sklearn_pipeline(*steps, memory=memory, verbose=verbose)
    if sampler_positions[-1] == len(steps) - 1:
        raise ValueError("A sampler must be followed by a final predictor")

    try:
        from imblearn.pipeline import Pipeline as ImbalancedPipeline
    except ImportError as exc:
        raise ImportError(
            "A pipeline with a sampler requires imbalanced-learn; "
            "install it with `pip install khipu-weave[sampling]`."
        ) from exc

    named_steps = []
    used_names = set()
    for estimator in steps:
        name = _pipeline_step_name(estimator)
        base_name = name
        suffix = 1
        while name in used_names:
            name = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(name)
        wrapped = (
            _AugmenterSampler(estimator)
            if isinstance(estimator, LLMSyntheticExampleAugmenter)
            else estimator
        )
        named_steps.append((name, wrapped))

    return ImbalancedPipeline(named_steps, memory=memory, verbose=verbose)
