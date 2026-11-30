# Testing and accuracy

[Project overview](../README.md) · [CSV pipeline](../pipeline/README.md)

The test suite checks implementation behavior using controlled model replies.
Benchmarks measure cleaning quality against known answers.

## Offline test suite

```bash
.venv/bin/python -m pytest -q
```

This runs the offline test suite. It checks conversions, validation, protected
columns, error handling and other implementation behaviour. It does not measure
accuracy of a real LLM.

## Scenario reports

```bash
.venv/bin/python examples/run_full_scenario.py \
  --output-dir .cache/learning-test-offline
```

The report at `.cache/learning-test-offline/report.html` shows each case’s input, expected
output, actual output and findings. The suite has 20 scenarios. Offline mode
skips the five requiring a real model and does not read `.env`.

The report separates **functional checks** from **quality targets**. For example,
calculating a median correctly passes a functional check. Restoring the hidden
original value is a separate quality question.

To include real-model cases, configure `.env` and run:

```bash
.venv/bin/python examples/run_full_scenario.py --live \
  --output-dir .cache/learning-test-live \
  --max-rpm 15 --max-requests 40
```

Live mode makes API requests and records provider failures. Each run requires a new
output directory.

## Benchmark labels

The books, laptop, and housing benchmarks introduce controlled errors into
reference tables. Labels identify the affected cells and expected repairs or
abstentions. Expected answers are kept out of model prompts. The scores measure
recovery of introduced errors.

## Metrics

| Measure | Plain meaning |
| --- | --- |
| Detection precision | Share of flagged cells with labeled errors |
| Detection recall | Share of labeled errors detected |
| Correct-repair rate | Share of repairable errors corrected |
| Repair accuracy | Share of edits to dirty cells that match the expected values |
| False edits | Count of edits to originally correct cells |
| Abstention preservation | Preservation of cells labeled for abstention |

Scores with a zero denominator are recorded as `null`. Duplicate detection,
outlier detection, and imputation use separate labels and scores.

## Experiment results

Development experiments have found false alerts, missed near-duplicates and
imperfect imputation. Some controlled repair cases worked well, but these small
samples do not establish accuracy on every dataset.

For the existing 100-row books experiment and label format, see the
[experiment reference](../reference/README.md#evaluation-and-existing-experiments).

The [benchmark notebooks](../../benchmarks/README.md) extend this workflow to
full datasets, with separate component scores and aggregate-only cell outputs.

## Release checks

Run the release check locally before pushing release code or uploading packages.
Use the checkout of `hazarcs/khipu-weave` for the commit you plan to tag, with
`build` and `twine` installed. Set `release_dir` to a fresh output directory for
the version you are preparing, and use the same checked files on GitHub and PyPI.

```bash
release_dir=dist/pypi-0.1.1
python -m build --outdir "$release_dir"
python scripts/check_release.py "$release_dir"
python -m twine check --strict "$release_dir"/*
```

The GitHub workflow runs the release check after its package build. Before
publishing, review any new third-party sources and report excerpts for licenses
and source records. [Example dataset sources and licenses](../../datasets/README.md)
