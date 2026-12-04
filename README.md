# khipu-weave

A Python package for cleaning tabular data with LLM-assisted rule discovery and
local validation. It standardizes categories and formats, flags possible errors,
and repairs values when the source row contains supporting evidence. The cleaning
pipeline preserves rows and records its findings in an audit report.

The package also supports using LLMs to add synthetic data by adding examples (rows) or features (columns).

## Installation

```bash
pip install khipu-weave
```

## Offline example

From the repository root after [installation](docs/pipeline/README.md#installation):

```bash
.venv/bin/python examples/run_full_scenario.py \
  --output-dir .cache/offline-check
```

The HTML report at `.cache/offline-check/report.html` contains inputs, expected
outputs, and observed results. Offline mode skips model-dependent cases. Each run
requires a new output directory.

## Quickstart

Open the [quickstart notebook](notebooks/00_quickstart.ipynb) to clean a CSV,
add an LLM-derived feature, and fit classifiers with and without synthetic
training rows using the same prepared data. The quickstart loads the books dataset
from Kaggle when run. [Dataset setup](datasets/README.md#books)

For research notebooks and experiment helpers, see [Benchmarks and experiments](benchmarks/README.md).

## Documentation

- [Project overview](docs/README.md)
- [CSV pipeline](docs/pipeline/README.md)
- [Cleaning methods](docs/cleaning/README.md)
- [Data quality checks](docs/quality/README.md)
- [Model backends](docs/backends/README.md)
- [Tests and benchmarks](docs/testing/README.md)
- [User notebooks](notebooks/README.md)
- [Benchmarks and experiments](benchmarks/README.md)
- [Configuration reference](docs/reference/README.md)
