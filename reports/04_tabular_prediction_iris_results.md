# Notebook 4 results · Iris

Results from the November 25, 2026 Iris experiments in the
[tabular prediction notebook](../benchmarks/notebooks/04_tabular_prediction.ipynb).

## Setup

- Dataset is the [150-row Iris dataset bundled with scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html).
  The four predictors are sepal length, sepal width, petal length, and petal
  width in centimeters. The target is the species (`setosa`, `versicolor`, or
  `virginica`).
- The stratified row split used a seed of 42 and a 25% test fraction. The
  training set had 112 flowers. The test set had 38 flowers (12 setosa,
  13 versicolor, and 13 virginica).
- Every variant trained a Random Forest and was scored on the same 38 real test
  flowers. Macro F1 gives each of the three species equal weight.
- The LLM stages used `gemini-3.5-flash-lite`. Gemini suggested the first five
  feature names. The next five names were supplied explicitly, and Gemini
  filled in the values for all ten. The feature requests contained measurements
  without species labels. The cleaning stage was disabled.
- Augmentation generated rows with derived features and species labels using
  only training examples as context. Each feature set requested 70 synthetic
  rows, at up to ten per request. Each augmentation checkpoint used a prefix
  of the same generated set for that feature set.

## Cumulative feature scores

Each row retains the earlier features. Changes are measured against the previous
row using unrounded scores. Accuracy changes are in percentage points.

| Features added | Feature added at this step | Accuracy | Macro F1 | Δ Accuracy (pp) | Δ Macro F1 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Baseline | 92.1% | 0.923 | — | — |
| 1 | Sepal area (cm²) | 92.1% | 0.923 | 0.0 | 0.000 |
| 2 | Petal area (cm²) | 92.1% | 0.923 | 0.0 | 0.000 |
| 3 | Sepal aspect ratio | 92.1% | 0.923 | 0.0 | 0.000 |
| 4 | Petal aspect ratio | 92.1% | 0.923 | 0.0 | 0.000 |
| 5 | Petal to sepal length ratio | 94.7% | 0.949 | +2.6 | +0.026 |
| 6 | Petal to sepal width ratio | 94.7% | 0.949 | 0.0 | 0.000 |
| 7 | Petal to sepal area ratio | **97.4%** | **0.974** | +2.6 | +0.026 |
| 8 | Sepal minus petal length (cm) | **97.4%** | **0.974** | 0.0 | 0.000 |
| 9 | Sepal minus petal width (cm) | **97.4%** | **0.974** | 0.0 | 0.000 |
| 10 | Petal perimeter proxy (cm) | 94.7% | 0.949 | −2.6 | −0.026 |

## Synthetic training examples

Each cell shows accuracy / macro F1. The two feature sets used separately
generated synthetic rows.

| Synthetic training rows | 5 added features | 10 added features |
| ---: | ---: | ---: |
| 0 | 94.7% / 0.949 | 94.7% / 0.949 |
| 20 | 94.7% / 0.949 | **97.4% / 0.974** |
| 40 | 94.7% / 0.949 | **97.4% / 0.974** |
| 60 | 94.7% / 0.949 | **97.4% / 0.974** |
| 69 | 94.7% / 0.949 | — |
| 70 | — | **97.4% / 0.974** |

The five-feature run collected 69 valid rows before reaching its attempt
limit. The ten-feature run initially encountered HTTP 503 during augmentation.
The completed cache contained all 70 valid rows, and the table uses that
completed result. Both experiments were reproduced from cache with zero new
API requests. The saved output gives no request total for the original live runs.

## Interpretation

- The baseline correctly classified 35 of 38 test flowers. Adding the fifth
  feature, the petal to sepal length ratio, brought that to 36. Adding the
  seventh feature, the petal to sepal area ratio, brought it to 37.
- Features 7–9 tied for the best score with real training rows. Adding the
  tenth feature brought accuracy back to 94.7% and macro F1 to 0.949.
- With five added features, augmentation left all 38 test predictions the same.
  With ten added features, the first 20 synthetic rows corrected one test
  prediction and matched the best feature-only score. Larger checkpoints had
  the same score as the 20-row checkpoint.
- One test prediction changes accuracy by about 2.6 percentage points. These
  results describe a single holdout split.
