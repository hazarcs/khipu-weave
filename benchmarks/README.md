# Benchmarks and experiments

These notebooks and helpers document research runs. For the short, reusable
scikit-learn example, start with the [quickstart](../notebooks/00_quickstart.ipynb).

## Notebooks

- [Books cleaning benchmark](notebooks/01_books_full_benchmark.ipynb) compares
  cleaning against known answers.
- [Book genre prediction](notebooks/03_books_genre_prediction.ipynb) compares
  experiments on a shared train/test split.
- [Tabular prediction experiments](notebooks/04_tabular_prediction.ipynb)
  compares configurable cleaning, feature and augmentation stages. It runs with
  scikit-learn's Iris dataset by default and supports on-demand books and Auto
  MPG presets as well as custom CSV data.

Saved tabular prediction results are available for [Books](../reports/04_tabular_prediction_results.md)
and [Iris](../reports/04_tabular_prediction_iris_results.md).

The longer [CSV cleaning walkthrough](../notebooks/02_clean_any_csv.ipynb) is
kept with the user-facing notebooks.

## Scripts

- `benchmark_cleaning.py` runs the older nine-fixture cleaning benchmark.
- `prepare_books_benchmark.py` prepares a controlled books sample without
  model requests.
- `books_prediction.py` contains the cached book genre experiment helper.

## Running the notebooks

From the repository root, install the notebook, sampling, and dataset extras.

```bash
python -m pip install -e ".[notebooks,sampling,datasets]"
```

Model-backed cells require provider settings in `.env`. The books notebooks and
preset fetch the books CSV from Kaggle using KaggleHub. The Auto MPG preset
reads the CSV from UCI. [Dataset setup](../datasets/README.md)

To generate a fresh 100-row books cleaning sample and its local scoring labels,
run the following. The script fetches the books CSV on demand. Pass `--input`
to use an existing CSV.

```bash
python benchmarks/prepare_books_benchmark.py --output-dir .cache/books-classification-100
```

The original prepared fixtures and source snapshots are needed for exact
reproduction of historical results. [About benchmark inputs](../datasets/README.md#benchmarks)
