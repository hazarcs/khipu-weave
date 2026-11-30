# Notebook 4 results · Amazon bestselling books

Results saved from the November 24, 2026 run of the
[tabular prediction notebook](../benchmarks/notebooks/04_tabular_prediction.ipynb).

## Setup

- Dataset: [Amazon bestselling books](../datasets/README.md#books).
  The target was `Genre` (`Fiction` or `Non Fiction`).
- Stratified row split with seed 42 and a 25% test fraction. There were 412 real
  training rows and 138 held-out rows (60 Fiction and 78 Non Fiction).
- The LLM stages used `gemini-3.5-flash-lite`. The notebook requested ten
  features and used nine after excluding `Genre` from the suggestions.
- Every variant was scored on the same real test rows. Macro F1 gives Fiction
  and Non Fiction equal weight. Augmentation used only training rows and labels.

## Cumulative scores

Each row retains the earlier features. Changes are measured against the previous
row. Accuracy changes are in percentage points.

| Variant | Feature added at this step | Accuracy | Macro F1 | Δ Accuracy (pp) | Δ Macro F1 | New API requests |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | — | 86.2% | 0.854 | — | — | 0 |
| Cleaned | — | 86.2% | 0.854 | 0.0 | 0.000 | 0 |
| 1 | Original Publication Year | 89.1% | 0.886 | +2.9 | +0.032 | 28 |
| 2 | Page Count | 92.0% | 0.918 | +2.9 | +0.031 | 29 |
| 3 | Publisher Type | 92.0% | 0.918 | 0.0 | 0.000 | 33 |
| 4 | Target Audience Age Group | 87.7% | 0.874 | −4.3 | −0.044 | 28 |
| 5 | Author Popularity Score | 89.1% | 0.889 | +1.4 | +0.015 | 28 |
| 6 | Book Format | 88.4% | 0.882 | −0.7 | −0.008 | 30 |
| 7 | Is Part of a Series | 89.9% | 0.896 | +1.4 | +0.014 | 32 |
| 8 | Subgenre | **94.9%** | **0.948** | +5.1 | +0.053 | 30 |
| 9 | Literary Award Winner | 91.3% | 0.911 | −3.6 | −0.037 | 31 |
| All nine + 20 synthetic examples | — | 91.3% | 0.911 | 0.0 | 0.000 | 5 |

The completed run made **274 new API requests**, including retries. It reused
the cleaned tables and the feature-discovery response from an earlier attempt.
A cache-only replay reproduced the scores with zero new API requests.

## Replaying later features without feature 4

The experiment skipped `Target Audience Age Group` and added the later features
in their original order. It used the previously generated values and made zero
new API requests. Each score cell shows accuracy / macro F1.

| Last feature added | Original sequence | Without feature 4 |
| --- | ---: | ---: |
| 5 · Author Popularity Score | 89.1% / 0.889 | 90.6% / 0.904 |
| 6 · Book Format | 88.4% / 0.882 | 93.5% / 0.933 |
| 7 · Is Part of a Series | 89.9% / 0.896 | 89.9% / 0.895 |
| 8 · Subgenre | 94.9% / 0.948 | 94.9% / 0.948 |
| 9 · Literary Award Winner | 91.3% / 0.911 | 93.5% / 0.933 |

## Final feature set with and without features 4 and 8

All variants include `Literary Award Winner` (feature 9). The augmented variants
use the same 20 synthetic rows with the indicated columns removed. This keeps
the training examples fixed while comparing feature sets.

| Features removed | Real training rows only | With the same 20 synthetic rows |
| --- | ---: | ---: |
| None | 91.3% / 0.911 | 91.3% / 0.911 |
| 4 · Target Audience Age Group | **93.5% / 0.933** | **95.7% / 0.956** |
| 8 · Subgenre | 90.6% / 0.903 | 89.9% / 0.896 |
| 4 and 8 | 89.1% / 0.888 | 89.9% / 0.894 |

## Interpretation

- Publication year and page count brought accuracy from 86.2% to 92.0%.
- `Subgenre` gave the largest increase between adjacent rows. Values such as
  `Historical Fiction` are closely related to the target. Feature discovery and
  inference received no per-book `Genre` labels.
- The best observed score was 95.7% accuracy and 0.956 macro F1 after dropping
  feature 4 and training with the same 20 cached synthetic examples.
- **61 of the 138 test rows** shared an exact title and author with a training
  row. The scores describe this split. A split grouped by book would measure
  performance on titles and authors that did not appear together in training.
