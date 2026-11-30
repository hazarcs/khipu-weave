# Advanced reference

[Project overview](../README.md)

Commands assume the repository root and its installed `.venv` environment.

## Cleaning settings

An optional `schema` maps selected columns to dictionaries of rules. Other visible
columns can provide context. Use `exclude_columns` to prevent both sending and editing fields.

| Schema field | Meaning |
| --- | --- |
| `type` | Required: `string`, `integer`, `number`, `boolean` or `datetime` |
| `description` | Explain the column meaning |
| `categories` | Nonempty list of permitted values; enables category mapping |
| `aliases` | Approved spelling/label → canonical-value mappings |
| `unit` | Target unit for supported conversions |
| `minimum`, `maximum` | Finite numeric bounds |
| `nullable` | Whether missing values are allowed; default true |
| `missing_policy` | `report` or `ignore`; flags missingness separately from validity |
| `source_columns` | Same-row fields authorized to establish repair values |
| `date_formats` | Additional complete accepted input formats, such as `%d/%m/%Y` |
| `decimal`, `thousands` | Primary numeric separators |
| `numeric_formats` | Additional accepted decimal/grouping conventions |
| `role` | Identifier, categorical, quantity, ordinal, datetime, boolean or text |
| `missing_values` | Declared literal missing markers for this column |

`deterministic=None` uses local rules for discovered plans and model proposals for
explicit schemas. `True` enables local rules for explicit schemas too; `False`
uses model proposals. Unresolved format/repair rows can still need the LLM.
`engine="python"` describes execution, not whether an inferred rule is correct.

`unseen_categories="preserve"` keeps unfamiliar transform-time labels unresolved;
`"suggest"` allows suggestions without updating fitted mappings. Default
`missing_policy="report"` reports selected missing values even when nullable.
`"ignore"` suppresses optional missingness reports; required-value violations
remain. A column policy takes precedence over the cleaner default.

### Validation rules

- Quotes must match visible cells in the same row. Invalid references and duplicate
  proposals for one cell are rejected.
- Category edits require unique supported normalization or an approved alias.
  Fuzzy/semantic similarity alone is insufficient.
- Repairs require authorized sources that are independently parseable and agree.
  Uncertainty, conflicting quantities or missing evidence cause abstention.
- Quantity/unit checks use Decimal/Fraction arithmetic; integer comparisons are
  exact, with `1e-12` relative/absolute tolerance for float proposals. GB and GiB differ.
- Malformed grouping, ambiguous numeric interpretations, vague quantities and unknown
  units remain for review. Additional numeric formats are accepted independently.
- ISO dates are accepted alongside configured input formats. Ambiguous/incomplete
  dates and invented time zones are not justified by a formatting request.
- Numeric dtypes are converted only when all values fit the rules and conversion
  preserves values. Large integers and unresolved mixed columns can stay object dtype.
- Inferred aliases/source permissions remain labeled `inferred`. A real quoted cell
  is not external factual verification.

Discovery sends at most 50 evenly spaced rows and 20 unique examples per column,
with profile strings clipped to 500 characters. It may make one focused follow-up
review for unresolved formats/source choices. Cleaning requests can contain full
visible values. Sampling can miss rare categories.

`cleaning_plan_` displays the fitted plan. To change its policy, construct and fit
a new cleaner with the reviewed schema/constraints. `fit_report_` positions refer
to distinct training category values, not original dataset row positions.
`report_` is replaced on each successful transform. Refit clears the in-memory cache.

### Comparison constraints

```python
constraints = [
    {"name": "chronology", "left": "start", "op": "le", "right": "end", "type": "datetime"}
]
```

Operators are `eq`, `ne`, `lt`, `le`, `gt`, `ge`, using numeric, datetime or string
comparisons. Missing/unparseable operands are reported as unable to compare.
Affected rules are checked together before a row's proposed edits are committed;
failed/unevaluable affected rules reject the row transaction. Prose constraints
are LLM advice, not executable guarantees. Generated code is never executed.

## Quality settings

Pass optional settings using `--quality-config path.json`; see
`examples/quality_config.json`. `--no-quality` disables additional stages.

| Option | Choices/default |
| --- | --- |
| `text_cleanup` | `basic` (default), `spaces`, `off` |
| `roles` | Column → role overrides; default empty |
| `missing_markers` | Column → approved marker list; default empty |
| `duplicate_columns` | Comparison columns; default all visible columns |
| `outliers` | `iqr` (default), `mad`, `off` |
| `outlier_columns`, `outlier_threshold` | Optional selection/threshold overrides |
| `sum_rules` | Optional component-sum rules |
| `near_duplicates` | False by default; enables extra LLM pair review |
| `near_duplicate_columns` | Optional comparison fields |
| `near_duplicate_threshold`, `near_duplicate_limit` | Defaults 0.9 and 25 pairs |
| `imputation` | Column → `median`, `most_frequent` or `constant`; default empty |
| `fill_values` | Explicit constants for constant imputation |

Basic text cleanup applies Unicode NFC, trims surrounding spaces and removes
zero-width-space/BOM artifacts. `spaces` also collapses internal whitespace.
Identifiers are protected; case is preserved in saved data.

Explicit roles override schema/heuristic roles, including in `OptionalImputer`.
Identifiers cannot be statistically imputed. Estimates must satisfy schema rules;
a fractional median is not automatically rounded into a count. No available
training statistic means the cell stays missing.

IQR uses multiplier 1.5; MAD uses modified-z threshold 3.5. At least five parseable
training values are needed. Automatic selection uses quantity roles, excluding
identifier/ordinal codes. Deviations from a zero-spread common value can be flagged.
Bounds use observed pre-imputation training data; final profiles inspect final data.

Sum-rule example:

```json
{"name": "parts", "total": "total", "parts": ["a", "b"], "tolerance": 0.01}
```

Sums are report-only and separate from cleaning row-transaction comparisons.
Missing operands produce unresolved findings rather than invented values.

Near-duplicate review uses bounded neighbouring candidates, at most 25 pairs by
default, five per request. Pairs outside candidate selection may be missed. Both
records must be quoted correctly. Judgments are `same_entity`, `different` or
`uncertain`; invalid references are unverified. Very long cells are skipped
rather than truncated to hide distinguishing suffixes. No rows are merged/deleted.

`drop_duplicate_rows(X, y, columns=[...])` deliberately removes rows and returns
`(X_retained, y_retained, positional_keep_mask)`. Choose observation identity and
comparison fields before using it; this utility is separate from normal transforms.

## Runner options

Default operation order is `categories,formats,detect,repair`. CSV/TSV values are
initially read as text: identifiers keep leading zeros, literal `NA` stays literal,
and blank fields become missing. All rows are processed unless limited.

| Option | Purpose |
| --- | --- |
| `--schema file.json` | Explicit column rules; bypass discovery |
| `--operations categories,formats,detect,repair` | Select/order operations |
| `--batch-size 20` | Default maximum rows in a cleaning request |
| `--local-rules auto/on/off` | Supported local execution |
| `--missing-policy report/ignore` | Optional missingness reports |
| `--delay-seconds 5` | Default extra spacing between logical calls |
| `--max-rpm 15` | Default HTTP attempt cap, including retries/fallback |
| `--sep ';'`, `--encoding utf-8` | Input settings; `.tsv` defaults to tabs |
| `--ground-truth labels.json` | Evaluate known answers locally |
| `--near-duplicates` | Extra LLM pair review |

Output-token limits trigger smaller cleaning batches; learned sizes are recorded.
Truncated responses are discarded; a single-row failure stops instead of looping.
At 15 RPM, HTTP attempts are spaced at least 4.05 seconds apart. This does not
coordinate separate programs or prevent token/daily quota/capacity failures.

Additional output files: `fit_findings.csv`, `unresolved.csv`,
`quality_profile.json`, `quality_findings.csv`, `duplicates.csv`,
`near_duplicates.csv`. HTML previews are limited; CSV files contain full results.
Failed runs retain safe failure/usage metadata when possible, without silently
producing a successful cleaned dataset. There is no automatic partial-run resume.

### Finding labels

| Label | Meaning |
| --- | --- |
| `applied` / `proposed` | Accepted change made / supported suggestion recorded |
| `flagged` | Possible problem reported |
| `review_required` | Interpretation needs review; no automatic edit |
| `unresolved` | Problem/missingness remains without a supported correction |
| `rejected` | Proposal/reference did not pass checks |
| `verified` | Supported under the supplied rules and implemented checks |
| `inferred` / `inferred_rule` | Underlying permission/rule came from the LLM |
| `estimated` | Statistical fill, not a recovered fact |

`verification` is not an accuracy score. The CSV runner requires stable row IDs
and exact quoted evidence for model issues. Standalone cleaners enable this with
`verify_issues=True`; false retains the older custom-backend issue format. Correct
references do not prove every semantic interpretation.

## Backend settings

[Model backends](../backends/README.md) covers the format/URL/model/key basics.
Keys are read at request time; no provider SDK is required by the package.

| Environment variable | Python setting / default |
| --- | --- |
| `LLM_API_FORMAT` | `api_format="auto"`; explicit template uses `openai` |
| `LLM_API_KEY_ENV` | `api_key_env="LLM_API_KEY"` |
| `LLM_AUTH_HEADER`, `LLM_AUTH_SCHEME` | Optional header/prefix override; empty scheme sends a raw key |
| `LLM_EXTRA_HEADERS_ENV` | Header JSON variable; `from_env` defaults to `LLM_EXTRA_HEADERS` |
| `LLM_API_VERSION` | Anthropic version; default `2026-10-21` |
| `LLM_TIMEOUT`, `LLM_MAX_RETRIES` | Defaults 120 seconds, 2 retries |
| `LLM_REQUESTS_PER_MINUTE` | `from_env`: 15; direct constructor: 0 (no gate) |
| `LLM_MAX_TOKENS` | Default 4096 |
| `LLM_TEMPERATURE` | Default 0; blank / Python `None` omits it |
| `LLM_TOKEN_PARAMETER` | OpenAI-compatible `max_tokens` or `max_completion_tokens` |
| `LLM_SYSTEM_ROLE` | `system`, OpenAI-compatible `developer`, or combined `user` |
| `LLM_JSON_MODE` | Optional supported native JSON mode; default false |
| `LLM_FALLBACK_MODEL` | Backup on same URL/format/key; blank disables it |

For a raw gateway key, use `LLM_AUTH_HEADER=api-key`, `LLM_AUTH_SCHEME=`.
For an existing key variable, set `LLM_API_KEY_ENV=MY_PROVIDER_KEY`. Additional
headers are read from a JSON environment variable, not retained as values in
backend state. Request logs exclude keys, prompts, provider bodies and thinking
traces. Reported token counts are not a guarantee of zero cost when absent.

Fallback happens once after exhausted HTTP 429 retries and persists for that run.
Authentication, invalid output and other failures do not trigger it. It shares the
primary's pacing gate. `auto` retains Google-hosted Gemma's native routing; other
cases use compatible Chat Completions. Switching models cannot guarantee quota.

Responses must contain final complete JSON objects. Refusal, tool-only output,
truncation and malformed envelopes fail visibly. JSON mode is not assumed for
Anthropic or Google-hosted Gemma. The configured Anthropic `2026-10-21` version
omits sampling parameters; earlier versions can send temperature. Some models
also need a different system role/token parameter or omitted temperature.

Existing process variables override `.env`. Reports/caches can still contain
source data. Endpoint access, model availability, quotas and service terms must
be checked for the configured account.

Protocol sources: [Anthropic Messages](https://platform.claude.com/docs/en/api/messages/create),
[Anthropic versions](https://platform.claude.com/docs/en/api/versioning),
[Gemini generateContent](https://ai.google.dev/api/generate-content),
[Ollama chat](https://docs.ollama.com/api/chat).

## Custom backends

Inject an object with `complete(system=..., payload=...) -> dict` to use another
SDK, signed endpoint or model loaded in Python. The cleaning and augmentation
estimators accept the same contract; the augmenter also accepts a plain callable.
Responses must match the requested operation's schema. A minimal bridge for your
own final-JSON generator is:

```python
import json


class LocalBackend:
    def __init__(self, generate_final_json):
        self.generate_final_json = generate_final_json

    def complete(self, *, system, payload):
        prompt = system + "\n\nInput JSON:\n" + json.dumps(payload, allow_nan=False)
        return json.loads(self.generate_final_json(prompt))
```

The callable must return final JSON, reject refusal/truncation and keep credentials
out of serialized state. Custom backends own their SDK requests, pacing/retries
and resources. The cleaner still validates plans/proposals, but its HTTP limiter
cannot count hidden requests in custom SDKs.

## Evaluation and existing experiments

Truth JSON contains `expected_records` for every input row/column, `errors` as
zero-based `[row_position, column]` pairs, optional `columns` and `abstain_cells`.
Excluded fields cannot be scored. Optional `schema` and `numeric_text_equivalence`
affect local scoring, not the cleaning plan.

Example for a made-up two-row genre/duration table:

```json
{
  "expected_records": [
    {"genre": "Fiction", "duration": 120},
    {"genre": "Poetry", "duration": 30}
  ],
  "errors": [[0, "genre"], [0, "duration"], [1, "duration"]],
  "columns": ["genre", "duration"],
  "abstain_cells": []
}
```

Labels must match the exact input rows/columns, including any `--limit` preview.
Expected edits must be labeled errors; other scored cells are valid negatives.
Datetime scoring can equate valid ISO representations of the same instant.
Numeric text equivalence can ignore routine CSV casts in declared numeric columns;
identifiers remain exact. Undefined ratios are null, not automatically perfect.

The original `datasets/benchmarks/books_100` experiment protected `Price` and
introduced errors in `Genre`. The current classification benchmark protects
`Genre` and includes `Price` among the features eligible for cleaning.

Prepare a fresh sample for the current task, protecting Genre and cleaning Price.
Install the `datasets` extra to let the preparation script fetch the books CSV
from Kaggle, or supply an existing CSV with `--input`. [Dataset setup](../../datasets/README.md#books)

```bash
.venv/bin/python benchmarks/prepare_books_benchmark.py \
  --output-dir .cache/books-classification-100

.venv/bin/python examples/run_cleaning.py \
  --input .cache/books-classification-100/input.csv \
  --ground-truth .cache/books-classification-100/labels.json \
  --output-dir .cache/books-labeled-check \
  --target Genre --batch-size 20 --max-rpm 15
```

The new 100-row sample has 40 repairable errors, 20 required abstentions and 540
valid scored cells. `Reference Notes` is synthetic repair evidence, not an original
Amazon field. Only `input.csv` enters cleaning. Labels, references and the scoring schema stay
local. Source values are a corruption baseline, not independently verified facts.
Benchmark READMEs/protocols retain sampling details.

`benchmarks/benchmark_cleaning.py` is the older nine-fixture benchmark (offline no-op unless
`--live`). `live_smoke_test.py` makes four live checks.
`benchmarks/prepare_books_benchmark.py` builds the controlled books input without model calls.

The earlier all-feature live run on 1 November 2026 used 18 HTTP attempts. A later
rescore fixed the test harness's target comparison without changing model outputs.
Quality targets exposed false alerts, imperfect estimates and low near-duplicate
recall (2/15 work-identity pairs in that fixture). Historical reports remain locally
under `.cache/` and are not shipped in the package.
