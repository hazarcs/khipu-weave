"""LLM-assisted tabular cleaning. Importing this package makes no API calls."""

from ._pipeline import make_pipeline
from .augmentation import LLMSyntheticExampleAugmenter
from .backend import BackendError, ChatBackend, FallbackBackend
from .cleaning import (
    LLMCategoryNormalizer,
    LLMDataCleaner,
    LLMErrorDetector,
    LLMFormatNormalizer,
    LLMValueRepairer,
)
from .duplicates import DuplicateDetector, LLMDuplicateReviewer, drop_duplicate_rows
from .feature_adder import LLMFeatureAdder
from .quality import (
    ColumnProfiler,
    ConsistencyChecker,
    MissingValueNormalizer,
    OptionalImputer,
    StatisticalOutlierDetector,
    TextCleaner,
)

__all__ = [
    "BackendError",
    "ChatBackend",
    "FallbackBackend",
    "LLMDataCleaner",
    "LLMCategoryNormalizer",
    "LLMErrorDetector",
    "LLMFormatNormalizer",
    "LLMValueRepairer",
    "LLMFeatureAdder",
    "LLMSyntheticExampleAugmenter",
    "make_pipeline",
    "ColumnProfiler",
    "ConsistencyChecker",
    "DuplicateDetector",
    "LLMDuplicateReviewer",
    "MissingValueNormalizer",
    "OptionalImputer",
    "StatisticalOutlierDetector",
    "TextCleaner",
    "drop_duplicate_rows",
]
