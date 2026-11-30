# Example datasets

The examples load data from its original providers. Use `datasets/` to keep
optional local CSVs in your checkout, where Git ignores them. Offline tests
generate their own fixtures.

The project's MIT license covers the software and documentation. Example data
is obtained under the terms of its source.

## Books

The books notebooks, feature-adder demo, and benchmark preparation script load
`bestsellers with categories.csv` from version 1 on Kaggle when run. KaggleHub caches it
outside the checkout by default. Install the `datasets` extra for the scripts.
Kaggle lists version 1 under CC0 1.0. [Amazon bestselling books](https://www.kaggle.com/datasets/sootersaalu/amazon-top-50-bestselling-books-2009-2019) · [Kaggle license metadata](https://www.kaggle.com/api/v1/datasets/metadata/sootersaalu/amazon-top-50-bestselling-books-2009-2019)

```bash
python -m pip install -e ".[datasets]"
```

The books classification task uses `Genre` as its target and `Price` as an input
feature. The cleaning pipeline excludes `Genre` from model prompts and edits.

## Optional datasets

- The Auto MPG preset in the tabular prediction notebook reads the official UCI
  CSV and excludes `car_name` from the predictors. A local override needs a
  numeric `mpg` column and at least one predictor such as `weight`.
  The dataset is licensed under CC BY 4.0. [UCI Auto MPG CSV](https://archive.ics.uci.edu/static/public/9/data.csv) · [R. Quinlan (1993), Auto MPG](https://doi.org/10.24432/C5859H) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- For new laptop price experiments, supply a local laptop CSV using the custom
  preset in the tabular prediction notebook. Kaggle labels the historical
  source “Other (specified in description).” Check the terms of your chosen file
  before sharing it.
  [Laptop Price on Kaggle](https://www.kaggle.com/datasets/muhammetvarl/laptop-price) · [Kaggle license metadata](https://www.kaggle.com/api/v1/datasets/metadata/muhammetvarl/laptop-price)
- For a new housing experiment, supply your own Ames Housing CSV or another
  housing dataset.

## Your own CSV

Set `CSV_PATH`, `TARGET`, and `DATASET_DESCRIPTION` in the classification
quickstart, or set `DATASET` and the target in the cleaning walkthrough. Pass
`--input` to the feature-adder demo or benchmark preparation script.
[User notebooks](../notebooks/README.md)

In the tabular prediction notebook, set `CSV_PATH` to supply a local file for
the Books or Auto MPG preset. For a different dataset, set `DATASET = "custom"`
along with `CSV_PATH`, `TARGET`, and `TASK`. For an offline example, use the
default Iris preset, which loads Fisher's 1936 Iris data included with scikit-learn.
[scikit-learn Iris dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html) · [Benchmark notebooks](../benchmarks/README.md)

## Benchmarks

The benchmark preparation script creates a local books sample with deliberate
errors and separate known answers. [Benchmark setup](../benchmarks/README.md#running-the-notebooks)

- `input.csv` contains the dirty data to give the cleaner.
- `labels.json` contains the expected answers used locally for scoring.
- `reference.csv` contains the original sampled values before deliberate errors.
- Protocol and metadata files record how the sample was prepared.

The historical Ames, books holdout, and laptop results depend on the exact
source snapshots, prepared fixture files, and implementation used for each run.
To repeat those runs, you need access to those original inputs.

Keep downloaded data and prepared labels local. Write new reports under
the Git-ignored `.cache/` directory.
