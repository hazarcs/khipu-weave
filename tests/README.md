# Automated code checks

[Testing and accuracy](../docs/testing/README.md)

```bash
.venv/bin/python -m pytest -q
```

These tests exercise the Python implementation without a real key, downloaded seed
data or hosted model requests. Where a model reply is needed, the test supplies
a controlled reply. The actual cleaner and its validation code still run.

For example, a test can propose an incorrect conversion and check that Python
rejects it. This proves the rejection logic works; it does not prove a real LLM
will always propose the correct conversion.

| Area | Test modules |
| --- | --- |
| Main cleaning classes | `test_cleaning.py`, `test_hybrid_cleaning.py` |
| Evidence and conversions | `test_verification.py`, `test_issue_references.py` |
| Local quality and duplicates | `test_quality.py`, `test_duplicates.py` |
| CSV workflow | `test_pipeline.py`, `test_quality_pipeline.py` |
| API connections | `test_backend.py`, `test_provider_backends.py` |
| Scores and example scenarios | `test_evaluation.py`, `test_full_scenario.py` |

To check one area, put its path after `pytest -q`, for example:

```bash
.venv/bin/python -m pytest -q tests/test_quality.py
```

Real-model quality is evaluated separately, as explained in the testing guide.

Notebook workflow checks in `test_notebook_workflows.py` require the optional
`notebooks` extra; without it those tests are skipped. CI installs it.
