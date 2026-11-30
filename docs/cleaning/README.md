# The LLM cleaning methods

[Project overview](../README.md) · [Other quality checks](../quality/README.md)

| Class | What it does | Small example |
| --- | --- | --- |
| `LLMCategoryNormalizer` | Standardizes equivalent category labels | `"non fiction"` → `"Non-Fiction"` |
| `LLMFormatNormalizer` | Converts how existing information is written | `"2 hours"` → `120`, with minutes as the chosen unit |
| `LLMErrorDetector` | Reports a possible error without editing it | An end date earlier than the start date |
| `LLMValueRepairer` | Recovers a value from approved evidence in that same row | Missing RAM → 8, when an authorized note explicitly states “RAM: 8 GB” |
| `LLMDataCleaner` | Runs the four operations together | Categories → formats → detection → repair |

## Combined cleaner

The four single-operation classes share the same cleaning engine.

```python
from khipu_weave import ChatBackend, LLMDataCleaner

cleaner = LLMDataCleaner(
    backend=ChatBackend.from_env(),
    exclude_columns=["Genre"],
    mode="propose",
)
# data is a pandas DataFrame
# preview = cleaner.fit_transform(data)
# print(cleaner.report_)
```

`fit_transform` makes model requests in this example. `Genre` is the books
classification target and is excluded from requests and edits.

## Schema discovery

Without `schema`, the model samples visible training rows and proposes types,
formats, categories, and evidence sources. The inferred plan is saved.

## Edit validation

Only selected cleaning columns can be edited. Other visible columns may provide
context. Excluded columns are neither sent to the LLM nor edited. A separately
supplied `y` is ignored; a target still inside the table must be excluded explicitly.

For repairs, an arbitrary quoted number is not enough. The source column must be
authorized, the quote must match the row and the supported sources must agree.
For example, a product name containing “2024” is not evidence of its price.

If information is missing or ambiguous, the value can remain unchanged and be
reported for review. Model confidence alone does not authorize an edit.

## Two modes

- `mode="propose"`: record suggestions and keep the data unchanged.
- `mode="apply"`: apply supported changes; uncertain proposals remain for review.

The original DataFrame is not modified in place. These transformers preserve
rows and column order. `cleaner.report_` is replaced on each transform.

Schema options and validation
rules are in the [advanced reference](../reference/README.md#cleaning-settings).
