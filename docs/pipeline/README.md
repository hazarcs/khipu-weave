# CSV pipeline

[Project overview](../README.md) · [Model backends](../backends/README.md)

The CSV pipeline runs the cleaning stages and writes the results. Commands assume
the repository root.

## Installation

Python 3.9+ is required.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

## Model configuration

Provider settings come from `.env`. The [backend reference](../backends/README.md)
lists the supported formats.

## Ten-row books preview

This **makes real model requests**. It processes only the first ten book rows and
records suggestions without editing their values. Supply a local CSV with a
`Genre` target for this preview. [Dataset setup](../../datasets/README.md#your-own-csv)

```bash
.venv/bin/python examples/run_cleaning.py \
  --input path/to/books.csv \
  --output-dir .cache/books-first-preview \
  --target Genre \
  --limit 10 \
  --mode propose \
  --max-rpm 15
```

| Option | Meaning |
| --- | --- |
| `--input` | Input CSV or TSV path |
| `--output-dir` | A new folder for this run's results |
| `--target Genre` | Keep Genre in the output, but exclude it from model requests and edits |
| `--limit 10` | Use only the first ten rows; omit it to process all rows |
| `--mode propose` | Keep values unchanged and record suggestions |
| `--max-rpm 15` | Pace this process's HTTP requests to at most 15 per minute |

The books example uses `Genre` as the classification target and `Price` as an input
feature. `--exclude column_a column_b` protects additional fields.

## Output files

The HTML report includes run status, a before-and-after preview, and findings.

| File | Contents |
| --- | --- |
| `cleaned.csv` | Resulting data; propose mode keeps the original values |
| `changes.csv` | Actual final changes; normally empty in propose mode |
| `findings.csv` | Suggestions, flags, accepted changes and rejected proposals |
| `cleaning_plan.json` | The rules the cleaner used |
| `summary.json` | Whether the run completed, counts and evaluation status |
| `requests.json` | Request counts, models and reported token usage |

Propose mode records findings even when the changes file is empty. Accuracy is
measured only when known answers are supplied.

## Apply mode

`--mode apply` runs the cleaner again and writes supported changes to a new output
directory. Model responses can differ between runs. Without `--limit`, the command
processes the full CSV.

The source file is preserved. Reports may include source values, including
retained private fields. `summary.json` and `requests.json` contain run and request
status when available. The RPM limit applies to this process.

[Runner options and output reference](../reference/README.md#runner-options)
