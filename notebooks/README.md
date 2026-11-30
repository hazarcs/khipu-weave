# User notebooks

- [Quickstart](00_quickstart.ipynb) cleans CSV data, adds an LLM-derived feature,
  and compares classifiers with and without synthetic training rows.
- [Clean any CSV](02_clean_any_csv.ipynb) is a longer walkthrough of the
  cleaning stages and their reports.

Install with `python -m pip install -e ".[notebooks,sampling,datasets]"` and
configure a provider in `.env` before running model-backed cells. Both notebooks
load the books CSV from Kaggle when run. To use your own file, set `CSV_PATH` in
the quickstart or `DATASET` in the cleaning walkthrough. [Dataset setup](../datasets/README.md)

For controlled evaluation and prediction experiments, see [Benchmarks and experiments](../benchmarks/README.md).
