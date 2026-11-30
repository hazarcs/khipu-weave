# Project overview

[Project home](../README.md)

## Tabular data cleaning

A table can contain useful information written inconsistently. For example, one
row says `"2 hours"` while another says `"30 minutes"`. Some category labels may
be misspelled, and some cells may be missing or incorrect.

The package identifies these problems, applies supported corrections, and records
the results. Column names and types vary by dataset.

The package supports cleaning, validated synthetic training rows and
LLM-inferred feature enrichment. See the [feature adder example](../examples/feature_adder_demo.py)
and the [scikit-learn quickstart](../notebooks/00_quickstart.ipynb).

The quickstart composes cleaning, feature addition, synthetic-row augmentation
and prediction in one scikit-learn-style pipeline. The target is held separately
from the feature table throughout training and evaluation.

## Synthetic training rows

`LLMSyntheticExampleAugmenter` asks the model for plausible new rows, then
validates field names, types, categories and ranges before appending them.
Every candidate is recorded in an audit report, and original rows keep their
positions. See [synthetic row augmentation](augmentation/README.md) for the
custom-callable contract and the separate-target workflow.

## Model inference and local validation

| Part | Job | Example |
| --- | --- | --- |
| LLM | Suggest what columns mean and which cleaning rules make sense | Recognize that a column contains durations |
| LLM | Suggest category mappings, supported repairs and contextual error flags | Suggest that two differently written labels may mean the same category |
| Python | Check references, types, supported conversions and rules | Check that 2 hours equals 120 minutes |
| Python | Run local checks and save the results | Find repeated rows and write the HTML report |

The LLM can still choose a wrong meaning or rule. A rule learned from the LLM is
recorded as inferred. Python checking its execution does not prove that the rule
is appropriate for the real world. Benchmarks compare the results with known answers.

A **cleaning plan** is a set of column rules: for example, “duration is a number
measured in minutes.” A **schema** is the dictionary describing those column rules.
Users may provide one; when they do not, the LLM tries to discover a plan.

## Duration normalization

This example converts synthetic duration values locally using an explicit schema.

```python
import pandas as pd
from khipu_weave import LLMFormatNormalizer

original = pd.DataFrame(
    {
        "duration": ["2 hours", "30 minutes"],
        "record_id": ["001", "002"],
    }
)

cleaner = LLMFormatNormalizer(
    schema={"duration": {"type": "integer", "unit": "minutes"}},
    deterministic=True,  # Use Python for this supported rule.
    exclude_columns=["record_id"],
)

cleaned = cleaner.fit_transform(original)
print(cleaned.to_dict("list"))
print(cleaner.report_[["column", "original", "proposed", "status"]])
```

The first print gives:

```text
{'duration': [120, 30], 'record_id': ['001', '002']}
```

The duration values now use minutes. The identifiers stay unchanged, including
the leading zeros. The original DataFrame is unchanged. `report_` explains the
changes from the latest call.

## LLM-assisted cleaning

```python
from khipu_weave import ChatBackend, LLMDataCleaner

cleaner = LLMDataCleaner(
    backend=ChatBackend.from_env(),
    exclude_columns=["record_id"],
)
cleaned = cleaner.fit_transform(original)
```

This example makes live requests using the configured [model backend](backends/README.md).
The model proposes a plan from the visible columns when a schema is absent.
Excluded columns stay out of requests and edits.

## Fitting and transforming

- `fit(train)` prepares a plan and learns mappings/statistics from training data.
- `transform(test)` uses the fitted plan on another table with the same columns.
- `fit_transform(train)` does both for the training table.

Fitting learns cleaning rules and statistics. In a prediction experiment, those
rules and statistics are fitted on the training split. The CSV runner processes
a single table.

## Repository layout

| Folder | Meaning |
| --- | --- |
| `src/khipu_weave/` | Installable Python package |
| `examples/` | Scripts that call the package |
| `tests/` | Automated checks of the code |
| `datasets/` | Setup notes and optional local data files |
| `benchmarks/` | Research notebooks and experiment helpers |
| `reports/` | Saved experiment results |
| `docs/` | Project documentation |
| `.cache/` | Local reports/results; ignored by Git |
