# Package modules

[Project overview](../../docs/README.md)

| Files | Responsibility |
| --- | --- |
| `__init__.py` | Public package exports, including `make_pipeline` |
| `cleaning.py` | Coordinate categories, formats, detection and repair |
| `augmentation.py` | Generate and validate synthetic training rows |
| `discovery.py` | Ask the LLM to propose a cleaning plan from training examples |
| `execution.py`, `verification.py` | Produce local corrections and check whether changes are supported |
| `quality.py` | Text, missing values, profiles, outliers, sums and imputation |
| `duplicates.py` | Find/review duplicate candidates and provide explicit row removal |
| `quality_pipeline.py` | Add the optional quality steps to the CSV workflow |
| `cleaning_pipeline.py`, `reporting.py` | Run a CSV and write the data/report files |
| `evaluation.py` | Compare results with known answers |
| `_pipeline.py` | Build scikit-learn pipelines with optional sampler support |
| `backend.py`, `_protocols.py`, `rate_limit.py` | Talk to models and pace HTTP requests |
| `_data.py`, `_schema.py`, `_evidence.py` | Shared value, rule and source-reference checks |
| `_prompts.py` | The instructions sent to the LLM |

The four single-operation transformers share the cleaning engine used by
`LLMDataCleaner`. Model requests occur during cleaning.
