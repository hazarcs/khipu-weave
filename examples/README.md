# Example scripts

[Project overview](../docs/README.md) · [CSV pipeline](../docs/pipeline/README.md)

Run scripts from the repository root with `.venv/bin/python` after installation.

## Pipeline and scenario runner

| Script | Output | Calls a model? |
| --- | --- | --- |
| `run_full_scenario.py` | Small test cases with expected/actual results in HTML | Only with `--live` |
| `run_cleaning.py` | Clean or inspect a CSV and write a report | Yes |

## Other examples

| File | Purpose |
| --- | --- |
| `automatic_cleaning.py` | Small live example where the LLM discovers the plan |
| `clean_csv.py` | Small live preview using rules from a schema JSON file |
| `feature_adder_demo.py` | Interactive feature-discovery example on the books CSV |
| `live_smoke_test.py` | Four small live integration checks |
| `quality_config.json` | Optional settings for local quality checks |
| `laptop_schema.json` | Example of user-supplied column rules |
| `scenarios/` | Test data, known answers and scoring/report code |

Expected answers are reserved for local evaluation. Each run requires a new
output path. Script options are available with `--help`.

Install `.[datasets]` to let `feature_adder_demo.py` fetch the books CSV from
Kaggle. Pass `--input` to use your own CSV. [Dataset setup](../datasets/README.md#books)
