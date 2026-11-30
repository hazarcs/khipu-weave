# Small cleaning test cases

[Testing and accuracy](../../docs/testing/README.md) · [Scripts](../README.md)

These are 20 made-up cases testing the cleaning functions. Each has input data
and expected behaviour. They are test fixtures, not a feature for generating
training rows.

```bash
.venv/bin/python examples/run_full_scenario.py \
  --output-dir .cache/scenario-example
```

This runs offline, skips the five model-dependent cases and does not read `.env`.
Open the output folder's `report.html` to compare input, expected and actual values.
See the testing guide before using `--live`, which makes real requests.

| File | What is inside |
| --- | --- |
| `fixtures.json` | Inputs and known answers |
| `runner.py` | Calls the package and saves each case's results |
| `scoring.py` | Checks outputs and calculates scores |
| `report.py` | Builds the readable HTML report |

A function can follow its configured rule correctly while producing an imperfect
estimate. That is why the report separates functional checks from quality scores.
