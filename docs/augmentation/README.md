# Synthetic row augmentation

[Project overview](../README.md) · [Model backends](../backends/README.md)

`LLMSyntheticExampleAugmenter` asks an LLM for new, plausible training rows and
validates every row before appending it. It is intended for small supervised
datasets where collecting more observations is expensive.

The input DataFrame and its index are never modified. The original rows keep
their positions; synthetic rows receive new index labels.

## Basic use with a custom callable

A backend is any object with `complete(system=..., payload=...)`, or a plain
callable with that signature. The callable owns authentication, SDK calls,
retries and pacing. It may return a dictionary or a JSON string.

```python
import json

import pandas as pd

from khipu_weave import LLMSyntheticExampleAugmenter


def my_backend(system: str, payload: dict) -> dict:
    prompt = system + "\n\nInput JSON:\n" + json.dumps(payload)
    text = call_my_model(prompt)  # your SDK or local model
    return json.loads(text)


train = pd.DataFrame(
    {
        "district": ["north", "south", "north", "east"],
        "rooms": [2, 4, 3, 2],
        "price": [210_000, 380_000, 295_000, 190_000],
    }
)

augmenter = LLMSyntheticExampleAugmenter(
    backend=my_backend,
    n_synthetic=8,
    samples_per_request=4,
    context_rows=20,
    random_state=0,
)

augmented = augmenter.fit_transform(train)
print(augmented.tail(8))
print(augmenter.report_[["attempt", "status", "reason"]])
```

The built-in backends work without a wrapper:

```python
from khipu_weave import ChatBackend, LLMSyntheticExampleAugmenter

augmenter = LLMSyntheticExampleAugmenter(
    backend=ChatBackend.from_env(),
    n_synthetic=8,
)
```

Importing the package makes no requests. Requests happen during `transform`
or `fit_resample`.

## Target handling

A transformer cannot make a separate `y` longer, so `fit_transform(X, y)` raises
when `y` is supplied. There are two supported choices.

1. Keep the target as a column of `X`. Name it with `target_column` so the model
   generates it jointly with the features:

```python
augmenter = LLMSyntheticExampleAugmenter(
    backend=my_backend,
    n_synthetic=8,
    target_column="price",
)
augmented = augmenter.fit_transform(train)
```

2. Keep `y` separate and use the imbalanced-learn-style `fit_resample` method:

```python
augmenter = LLMSyntheticExampleAugmenter(backend=my_backend, n_synthetic=8)
X_augmented, y_augmented = augmenter.fit_resample(train.drop(columns="price"), train["price"])
```

`fit_resample` shows the target to the model with the examples and asks for it
in each generated record. Generated targets are validated against observed
classes or `target_schema`, but are not added to the returned feature frame.
The accepted target values are available in `synthetic_targets_`.

## Schema and validation

Columns absent from `schema` receive a conservative inferred rule:

| Observed column | Inferred rule |
| --- | --- |
| Boolean dtype | `boolean` |
| Integer dtype | `integer` |
| Floating dtype | `number` |
| Datetime dtype | `datetime` |
| String values, at most 20 unique and at most half the rows | `string` with observed `categories` |
| Other string values | free `string` |

An explicit schema uses the same fields as `LLMDataCleaner`, including `type`,
`categories`, `minimum`, `maximum`, `nullable`, `unit` and `description`.
Every generated row must contain exactly the requested fields, obey the schema,
and differ from every training row and earlier synthetic row. Rejected
candidates stay in `report_`; they are never appended.

`n_synthetic` is a target. If the model cannot produce enough valid rows,
`allow_partial=False` (the default) raises after storing the audit attributes.
Set `allow_partial=True` to accept the valid subset.

## Columns that must not be generated

Use `exclude_columns` for identifiers, free-text notes and protected fields.
Excluded columns are neither sent to the model nor generated. Appended rows
receive missing values in those columns, which may upcast an integer column to
a nullable or object dtype.

```python
augmenter = LLMSyntheticExampleAugmenter(
    backend=my_backend,
    n_synthetic=5,
    exclude_columns=["record_id", "internal_note"],
)
```

## Audit attributes

| Attribute | Meaning |
| --- | --- |
| `schema_` | Fitted schema, in input column order |
| `synthetic_records_` | Rows appended by the latest call |
| `synthetic_row_index_` | Index labels assigned to those rows |
| `synthetic_targets_` | Generated targets from `fit_resample` |
| `n_synthetic_` | Number of rows appended by the latest call |
| `report_` | One row per candidate with `attempt`, `status`, `reason`, `record` |
| `target_name_`, `target_schema_` | External target metadata from `fit_resample` |

`report_` statuses are `accepted`, `rejected`, `unused` (valid but beyond the
requested count) and `empty` (the model returned no records for one attempt).

## sklearn integration

The estimator implements `fit`, `transform`, `fit_transform`,
`get_feature_names_out`, `get_params` and `set_params`. Run augmentation before
creating a standard `Pipeline` that receives a separate `y`; a pipeline cannot
lengthen `y` automatically. For a pipeline with `y=None`, the target may stay in
`X` and be selected by a later `ColumnTransformer`.

The LLM can propose plausible but factually wrong combinations. Python checks
types, ranges and categories, not real-world truth. Review generated rows and
keep the report with any experiment.
