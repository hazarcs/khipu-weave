# Other quality checks

[Project overview](../README.md) · [Cleaning methods](../cleaning/README.md)

These functions handle common table problems alongside the LLM cleaning methods.
Most run in ordinary Python. All examples below are made up.

| Function/class | Purpose | Example | Uses an LLM? |
| --- | --- | --- | --- |
| `ColumnProfiler` | Summarize columns and suggest their roles | Identify an empty column or an identifier | No; can also use roles from the LLM plan |
| `TextCleaner` | Clean surrounding spaces and invisible text artifacts | `"  Laptop  "` → `"Laptop"` | No |
| `MissingValueNormalizer` | Convert declared missing-value markers | `"?"` → missing, if approved for that column | No; the plan may suggest markers |
| `StatisticalOutlierDetector` | Flag values far from the training distribution | Flag a very large weight for review | No |
| `ConsistencyChecker` | Check declared sums between columns | Flag when `total` differs from `a + b` | No; the plan may suggest a sum rule |
| `DuplicateDetector` | Report exact or normalized matching rows | Find matching comparison fields after space/case normalization | No |
| `LLMDuplicateReviewer` | Ask whether similar records describe the same entity | Compare two slightly different book titles and their other fields | Yes |
| `OptionalImputer` | Fill missing values using an explicitly chosen estimate | Fill a missing value with the training median | No |
| `drop_duplicate_rows` | Explicitly remove repeated rows and keep `y` aligned | Remove later copies using chosen comparison columns | No |

## CSV runner defaults

Basic text cleanup, column summaries, missing-marker checks, duplicate candidates
and IQR outlier detection are enabled. Supported sum rules are checked when
available. The runner keeps all rows.

**LLM near-duplicate review and imputation are off by default.** Both require explicit configuration.

## Three important distinctions

**Unusual does not mean wrong.** A genuinely expensive laptop can be a statistical
outlier. The detector flags the price and preserves its value.

**Same entity does not mean duplicate observation.** A book appearing in two
different years can be two valid rows. Duplicate candidates need a decision about
what one observation means before removal.

**An estimate is not a recovered fact.** Suppose observed values are 1 and 3.
Their median is 2, but the missing original might have been 7. An imputer can
calculate correctly and still fail to reconstruct the real value.

## A small imputation example

This runs locally and needs no API key:

```python
import pandas as pd
from khipu_weave import OptionalImputer

train = pd.DataFrame({"quantity": [1, None, 3]})
imputer = OptionalImputer(strategies={"quantity": "median"})
result = imputer.fit_transform(train)
print(result["quantity"].tolist())  # [1, 2, 3], possibly displayed as floats
print(imputer.report_)  # The estimate is labeled "estimated".
```

Fit on training data only. Identifiers are protected from statistical imputation.
Literal `NA` and zero are not globally treated as missing; their meaning depends
on the column. Whitespace inside free text is not collapsed by default.

The runner saves these checks in `quality_profile.json`, `quality_findings.csv`,
`duplicates.csv` and `near_duplicates.csv`. See [CSV pipeline](../pipeline/README.md)
for the main output files and [the reference](../reference/README.md#quality-settings)
for optional settings.
