"""Automatic or schema-guided cleaning; preserves samples and executes no model code."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from numbers import Integral

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ._data import REPORT_COLUMNS, _key, _scalar
from ._evidence import matches_row_evidence, valid_issue
from ._prompts import SYSTEM, TASK_GUIDANCE
from ._schema import invalid_value, validate_schema
from .backend import BackendError
from .discovery import DiscoveryPlanError, discover_plan
from .execution import local_candidate
from .verification import check_rules, validate_rules, verify_change

OPERATIONS = {"categories", "detect", "repair", "formats"}


class LLMDataCleaner(TransformerMixin, BaseEstimator):
    """Apply one or more LLM-assisted operations to a pandas DataFrame.

    Parameters
    ----------
    backend : object, optional
        Implements complete(system=..., payload=...) -> dict. If omitted, an
        environment-configured ChatBackend is created on the first request.
    schema : dict, optional
        Omit to discover a cleaning plan from visible training data.
        Selected column names mapped to rules: type (required), description,
        categories, aliases, source_columns, unit, date_formats, decimal,
        thousands, numeric_formats, minimum, maximum, nullable. Other input columns provide
        context unless explicitly excluded. Only schema columns may be edited.
    operations : tuple
        categories, formats, detect, repair, in execution order.
    mode : str
        apply edits data; propose records validated suggestions without edits.
    exclude_columns : sequence, optional
        Columns that must neither be sent to the model nor edited.
    constraints : sequence of str or dict, optional
        Prose is advisory. Structured name/left/op/right/type comparisons execute
        independently; no generated code or arbitrary expressions are executed.
    batch_size : int
        Rows per request. Evidence is limited to the same row.
    cache : bool
        Cache identical requests in memory for this fitted instance. Refit clears
        the cache. Responses are not automatically written to disk.
    unseen_categories : str
        preserve leaves unfamiliar labels unresolved; suggest requests bounded
        suggestions without updating fitted mappings. Unverified edits need review.
    deterministic : bool or None
        None executes supported rules locally for discovered plans. True enables
        this for explicit schemas too; False retains model-driven execution.
    missing_policy : str
        report lists remaining missing selected values without guessing. ignore
        suppresses optional missingness reports; required schema violations remain.
        A column's missing_policy overrides this default, independently of nullable.
    verify_issues : bool
        Require stable row tokens and exact quoted issue evidence. The CSV runner
        enables this; False retains legacy custom-backend issue responses.

    Attributes
    ----------
    report_ : DataFrame
        Per-cell findings for the latest successful transform (not accumulated).
    category_mappings_ : dict
        Frozen training-derived mappings. Unseen categories are left unresolved.
    """

    def __init__(
        self,
        backend=None,
        schema=None,
        operations=("categories", "formats", "detect", "repair"),
        mode="apply",
        exclude_columns=None,
        constraints=None,
        batch_size=20,
        cache=True,
        unseen_categories="preserve",
        deterministic=None,
        missing_policy="report",
        verify_issues=False,
    ):
        self.backend = backend
        self.schema = schema
        self.operations = operations
        self.mode = mode
        self.exclude_columns = exclude_columns
        self.constraints = constraints
        self.batch_size = batch_size
        self.cache = cache
        self.unseen_categories = unseen_categories
        self.deterministic = deterministic
        self.missing_policy = missing_policy
        self.verify_issues = verify_issues

    def _frame(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame with named columns")
        if not X.columns.is_unique or not all(isinstance(c, str) for c in X.columns):
            raise ValueError("Column names must be unique strings")

    def fit(self, X: pd.DataFrame, y=None) -> LLMDataCleaner:
        """Freeze schema and learn category mappings from X only; y is ignored."""
        # Invalidate old fitted state even if a subsequent fit fails.
        for attr in (
            "schema_",
            "feature_names_in_",
            "n_features_in_",
            "report_",
            "category_mappings_",
            "fit_report_",
            "_backend",
            "_cache",
            "effective_batch_sizes_",
            "_category_suggestions",
            "_rules",
            "cleaning_plan_",
            "_inferred_schema",
            "discovery_plan_",
            "_local_enabled",
            "_inferred_rule_names",
        ):
            self.__dict__.pop(attr, None)
        self._frame(X)
        if not isinstance(self.verify_issues, bool):
            raise ValueError("verify_issues must be boolean")
        if self.deterministic is not None and not isinstance(self.deterministic, bool):
            raise ValueError("deterministic must be None, True or False")
        if self.missing_policy not in ("report", "ignore"):
            raise ValueError("missing_policy must be report or ignore")
        if self.mode not in {"apply", "propose"}:
            raise ValueError("mode must be apply or propose")
        if self.unseen_categories not in {"preserve", "suggest"}:
            raise ValueError("unseen_categories must be preserve or suggest")
        if (
            not isinstance(self.operations, (tuple, list))
            or not self.operations
            or any(o not in OPERATIONS for o in self.operations)
            or len(set(self.operations)) != len(self.operations)
        ):
            raise ValueError("Specify unique supported operations")
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, Integral)
            or self.batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        excluded = tuple(self.exclude_columns or ())
        if any(c not in X for c in excluded):
            raise ValueError("Excluded column is absent from input")
        if self.constraints is not None and not isinstance(self.constraints, (list, tuple)):
            raise ValueError("constraints must be a sequence of strings or rule dictionaries")
        visible = [c for c in X.columns if c not in excluded]
        for row in X[visible].itertuples(index=False, name=None):
            for value in row:
                _scalar(value)
        self._backend = self.backend
        self._cache = {}
        self.effective_batch_sizes_ = {op: self.batch_size for op in self.operations}
        plan = None
        if self.schema is None:
            if X.empty or not visible:
                raise ValueError("Automatic discovery needs nonempty visible training data")
            if self._backend is None:
                from .backend import ChatBackend

                self._backend = ChatBackend.from_env()
            plan = discover_plan(X[visible], self._backend, _scalar, self.operations)
        self.discovery_plan_ = copy.deepcopy(plan)
        schema = plan["schema"] if plan is not None else self.schema
        constraints = list(self.constraints or ())
        # Explicit constraints take precedence over inferred rules with the same name.
        names = {
            r["name"] for r in constraints if isinstance(r, dict) and isinstance(r.get("name"), str)
        }
        inferred_rules = (
            [
                r
                for r in plan["constraints"]
                if not isinstance(r.get("name"), str) or r["name"] not in names
            ]
            if plan
            else []
        )
        constraints.extend(inferred_rules)
        if not isinstance(schema, dict) or not schema:
            raise ValueError("Supply a nonempty column schema")
        try:
            validate_schema(schema, visible)
            rules = validate_rules(constraints, visible, schema)
        except ValueError as exc:
            if plan is not None:
                raise DiscoveryPlanError("Invalid discovered cleaning plan: " + str(exc)) from None
            raise
        self.schema_ = copy.deepcopy(schema)
        self._inferred_schema = plan is not None
        self._local_enabled = (
            self._inferred_schema if self.deterministic is None else self.deterministic
        )
        self._inferred_rule_names = {r["name"] for r in inferred_rules}
        self.cleaning_plan_ = {
            "origin": "inferred" if plan else "explicit",
            "schema": copy.deepcopy(schema),
            "constraints": copy.deepcopy(constraints),
            "reason": plan["reason"] if plan else "User-supplied schema",
            "discovery_review": copy.deepcopy(plan.get("discovery_review")) if plan else None,
            "sum_rules": copy.deepcopy(plan.get("sum_rules", [])) if plan else [],
        }
        self._excluded = excluded
        self._constraints = tuple(copy.deepcopy(constraints))
        self._rules = rules
        self._columns = list(X.columns)
        self.category_mappings_ = {}
        self._category_suggestions = {}
        fit_reports = []
        try:
            if "categories" in self.operations:
                for column, spec in self.schema_.items():
                    if "categories" not in spec:
                        continue
                    unique = X[[column]].drop_duplicates().reset_index(drop=True)
                    _, reports = self._execute(unique, "categories", {column: spec})
                    fit_reports.extend(reports)
                    mapping = {_key(v): _scalar(v) for v in spec["categories"]}
                    suggestions = {}
                    for item in reports:
                        if item["status"] in {"applied", "proposed"}:
                            mapping[_key(item["original"])] = item["proposed"]
                        elif item["status"] == "review_required":
                            suggestions[_key(item["original"])] = item
                    self.category_mappings_[column] = mapping
                    self._category_suggestions[column] = suggestions
        except Exception:
            self.__dict__.pop("schema_", None)
            raise
        self.n_features_in_ = X.shape[1]
        import numpy as np

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.fit_report_ = pd.DataFrame(fit_reports, columns=REPORT_COLUMNS)
        self.report_ = pd.DataFrame(columns=REPORT_COLUMNS)
        return self

    def _complete(self, payload: dict) -> dict:
        key = json.dumps(payload, sort_keys=True, allow_nan=False)
        if self.cache and key in self._cache:
            return copy.deepcopy(self._cache[key])
        if self._backend is None:
            from .backend import ChatBackend

            self._backend = ChatBackend.from_env()
        limit = self.effective_batch_sizes_[payload["operation"]]
        if len(payload["records"]) > limit:
            response = self._split_request(payload, limit)
        else:
            try:
                reference_guidance = (
                    "\nVerified-issue protocol overrides the issue shape above: EVERY issue must "
                    "have exactly row, row_id, column, original, evidence, reason. Copy row_id "
                    "from row_ids[row], original from records[row][column], and evidence from "
                    "actual cells in that SAME row. Include the flagged cell in evidence. "
                    "Do not put row IDs inside the data records. Changes retain their existing shape."
                    if self.verify_issues
                    else ""
                )
                response = self._backend.complete(
                    system=SYSTEM + "\n" + TASK_GUIDANCE[payload["operation"]] + reference_guidance,
                    payload=payload,
                )
            except BackendError as exc:
                if exc.reason_code != "output_limit" or len(payload["records"]) <= 1:
                    raise
                limit = max(1, len(payload["records"]) // 2)
                self.effective_batch_sizes_[payload["operation"]] = limit
                response = self._split_request(payload, limit)
        if (
            not isinstance(response, dict)
            or set(response) != {"changes", "issues"}
            or not isinstance(response["changes"], list)
            or not isinstance(response["issues"], list)
        ):
            raise ValueError("Expected an LLM JSON object containing changes and issues arrays")
        if self.cache:
            self._cache[key] = copy.deepcopy(response)
        return response

    def _split_request(self, payload: dict, size: int) -> dict:
        """Reassemble valid subbatch responses without accepting cross-batch indices."""
        merged = {"changes": [], "issues": []}
        for offset in range(0, len(payload["records"]), size):
            records = payload["records"][offset : offset + size]
            child = {**payload, "records": records}
            if "row_ids" in payload:
                child["row_ids"] = payload["row_ids"][offset : offset + size]
            response = self._complete(child)
            for field in merged:
                for item in response[field]:
                    item = copy.deepcopy(item)
                    if isinstance(item, dict):
                        row = item.get("row")
                        if (
                            isinstance(row, int)
                            and not isinstance(row, bool)
                            and 0 <= row < len(records)
                        ):
                            item["row"] = row + offset
                        else:
                            item["row"] = -1
                    merged[field].append(item)
        return merged

    _invalid = staticmethod(invalid_value)

    def _record(
        self,
        operation,
        X,
        row,
        column,
        proposed,
        status,
        reason,
        evidence,
        verification="not_applicable",
        engine=None,
    ):
        valid_row = isinstance(row, int) and not isinstance(row, bool) and 0 <= row < len(X)
        if getattr(self, "_inferred_schema", False) and column in self.schema_:
            spec = self.schema_[column]
            if verification == "verified" and valid_row:
                original = _scalar(X.iat[row, X.columns.get_loc(column)])
                independent_spec = {k: v for k, v in spec.items() if k != "aliases"}
                support, _ = verify_change(original, proposed, independent_spec, {}, [], operation)
                if support is not True:
                    verification = "inferred"
                    reason = "LLM-inferred rule (not independently established): " + reason.replace(
                        "Independently verified training category mapping",
                        "Learned category mapping",
                    )
        if operation == "constraints" and any(
            name in reason for name in getattr(self, "_inferred_rule_names", ())
        ):
            verification = "inferred_rule"
            reason = "LLM-inferred relationship: " + reason
        if not engine:
            local = operation in {"missing", "validation", "constraints"} or reason.startswith(
                "Unresolved schema violation"
            )
            engine = "python" if local else "llm"
        return {
            "operation": operation,
            "row_position": row if valid_row else None,
            "row_index": X.index[row] if valid_row else None,
            "column": column,
            "original": (
                _scalar(X.iat[row, X.columns.get_loc(column)])
                if valid_row and isinstance(column, str) and column in X
                else None
            ),
            "proposed": proposed,
            "status": status,
            "reason": reason,
            "evidence": evidence,
            "verification": verification,
            "engine": engine,
        }

    def _commit_transactions(
        self, result: pd.DataFrame, pending: dict, records: list, offset: int = 0
    ) -> None:
        """Apply independently verified row edits together or reject the whole row."""
        for row, entries in pending.items():
            candidate = dict(records[row])
            candidate.update({e["column"]: e["proposed"] for e in entries})
            edited = {e["column"] for e in entries}
            affected = [
                r
                for r in self._rules
                if edited & {r["left"], r["right"]}
                and r["left"] in candidate
                and r["right"] in candidate
            ]
            failed = [reason for _, _, reason in check_rules(candidate, self.schema_, affected)]
            for entry in entries:
                column = entry["column"]
                if failed:
                    entry.update(
                        status="rejected", verification="unverified", reason="; ".join(failed)
                    )
                elif entry["status"] == "applied":
                    result[column] = result[column].astype(object)
                    result.iat[offset + row, result.columns.get_loc(column)] = entry["proposed"]

    def _execute(self, X: pd.DataFrame, operation: str, schema: dict) -> tuple:
        if not self._local_enabled or operation == "detect":
            return self._execute_model(X, operation, schema)
        result = X.copy(deep=True)
        reports, pending = [], {}
        visible = [c for c in X if c not in self._excluded]
        records = [
            {c: _scalar(v) for c, v in zip(visible, row)}
            for row in X[visible].itertuples(index=False, name=None)
        ]
        for row, context in enumerate(records):
            for column, spec in schema.items():
                original = context[column]
                if (
                    operation == "repair"
                    and original is not None
                    and not self._invalid(original, spec)
                ):
                    continue
                candidate = local_candidate(original, spec, context, operation)
                if candidate is None:
                    continue
                value, evidence, reason = candidate
                if _key(value) == _key(original) or self._invalid(value, spec):
                    continue
                if operation != "repair":
                    evidence = [{"column": column, "value": original}]
                supported, explanation = verify_change(
                    original, value, spec, context, evidence, operation
                )
                if supported is not True:
                    continue
                entry = self._record(
                    operation,
                    X,
                    row,
                    column,
                    value,
                    "applied",
                    reason + " (" + explanation + ")",
                    evidence,
                    "verified",
                    engine="python",
                )
                reports.append(entry)
                pending.setdefault(row, []).append(entry)
        # Simulate local changes even in propose mode to avoid duplicate model calls.
        # No simulated values are returned to the caller in propose mode.
        self._commit_transactions(result, pending, records)
        if self.mode == "propose":
            for entry in reports:
                if entry["status"] == "applied":
                    entry["status"] = "proposed"
        positions = []
        for row in range(len(result)):
            for column, spec in schema.items():
                value = _scalar(result.iat[row, result.columns.get_loc(column)])
                missing = (
                    value is None
                    and operation == "repair"
                    and spec.get("missing_policy", self.missing_policy) == "report"
                )
                if self._invalid(value, spec) or missing:
                    positions.append(row)
                    break
        if positions:
            subset, entries = self._execute_model(result.iloc[positions], operation, schema)
            for entry in entries:
                if entry["row_position"] is not None:
                    entry["row_position"] = positions[entry["row_position"]]
            reports.extend(entries)
            if self.mode == "apply":
                for local, position in enumerate(positions):
                    for column in schema:
                        value = subset.iat[local, subset.columns.get_loc(column)]
                        if _key(value) != _key(
                            result.iat[position, result.columns.get_loc(column)]
                        ):
                            result[column] = result[column].astype(object)
                            result.iat[position, result.columns.get_loc(column)] = value
        return (result if self.mode == "apply" else X.copy(deep=True)), reports

    def _execute_model(self, X: pd.DataFrame, operation: str, schema: dict) -> tuple:
        result = X.copy(deep=True)
        reports = []
        visible = [c for c in X.columns if c not in self._excluded]
        for offset in range(0, len(X), self.batch_size):
            batch = X.iloc[offset : offset + self.batch_size]
            records = [
                {c: _scalar(v) for c, v in zip(visible, row)}
                for row in batch[visible].itertuples(index=False, name=None)
            ]
            payload = {
                "operation": operation,
                "schema": schema,
                "constraints": list(self._constraints),
                "records": records,
            }
            if self.verify_issues:
                payload["row_ids"] = [
                    "r_"
                    + hashlib.sha256(
                        (str(offset + i) + ":" + json.dumps(record, sort_keys=True)).encode()
                    ).hexdigest()[:20]
                    for i, record in enumerate(records)
                ]
            response = self._complete(payload)
            counts = Counter(
                (p.get("row"), p.get("column"))
                for p in response["changes"]
                if isinstance(p, dict)
                and isinstance(p.get("row"), int)
                and isinstance(p.get("column"), str)
            )
            pending = {}
            for proposal in response["changes"]:
                if not isinstance(proposal, dict):
                    raise ValueError("Every change must be an object")
                row, column = proposal.get("row"), proposal.get("column")
                value, evidence = proposal.get("value"), proposal.get("evidence")
                reason = proposal.get("reason")
                valid_row = (
                    isinstance(row, int) and not isinstance(row, bool) and 0 <= row < len(batch)
                )
                error = ""
                verified, verification_reason = None, ""
                if not valid_row or not isinstance(column, str) or column not in schema:
                    error = "Invalid row or noneditable column"
                elif operation == "detect":
                    error = "Detection cannot modify values"
                elif set(proposal) != {"row", "column", "value", "reason", "evidence"}:
                    error = "Invalid change fields"
                elif counts[(row, column)] != 1:
                    error = "Conflicting or duplicate proposals for one cell"
                elif not isinstance(reason, str) or not reason.strip():
                    error = "Missing reason"
                elif not isinstance(evidence, list) or not evidence:
                    error = "Missing supporting row evidence"
                else:
                    if not matches_row_evidence(evidence, records[row]):
                        error = "Evidence does not match a visible source cell"
                    if not error:
                        error = self._invalid(value, schema[column])
                    if not error:
                        verified, verification_reason = verify_change(
                            records[row][column],
                            value,
                            schema[column],
                            records[row],
                            evidence,
                            operation,
                        )
                        if verified is False:
                            error = verification_reason
                absolute_row = offset + row if valid_row else None
                if not error and _key(value) == _key(batch.iat[row, batch.columns.get_loc(column)]):
                    continue
                if error:
                    status = "rejected"
                elif verified is not True:
                    status = "review_required"
                else:
                    status = "applied" if self.mode == "apply" else "proposed"
                entry = self._record(
                    operation,
                    X,
                    absolute_row,
                    column,
                    value,
                    status,
                    error or f"{reason} ({verification_reason})",
                    evidence,
                    "verified" if verified is True and not error else "unverified",
                )
                reports.append(entry)
                if status in {"applied", "proposed"}:
                    pending.setdefault(row, []).append(entry)
            self._commit_transactions(result, pending, records, offset)
            for issue in response["issues"]:
                if not valid_issue(issue, records, schema, payload.get("row_ids")):
                    item = issue if isinstance(issue, dict) else {}
                    local_row = item.get("row")
                    valid_row = (
                        isinstance(local_row, int)
                        and not isinstance(local_row, bool)
                        and 0 <= local_row < len(batch)
                    )
                    column = item.get("column")
                    if not isinstance(column, str) or column not in visible:
                        column = None
                    reports.append(
                        self._record(
                            operation,
                            X,
                            offset + local_row if valid_row and not self.verify_issues else None,
                            column,
                            None,
                            "rejected",
                            "Invalid or mismatched LLM issue reference; no finding assigned to a row",
                            [],
                        )
                    )
                    continue
                reports.append(
                    self._record(
                        operation,
                        X,
                        offset + issue["row"],
                        issue["column"],
                        None,
                        "flagged",
                        issue["reason"],
                        issue.get("evidence", []),
                    )
                )
        # A model may omit a problematic cell. Deterministic schema checks must
        # still expose that gap; they do not invent a correction or another call.
        reported = {
            (r["row_position"], r["column"]) for r in reports if isinstance(r["column"], str)
        }
        for row in range(len(result)):
            for column, spec in schema.items():
                violation = self._invalid(
                    _scalar(result.iat[row, result.columns.get_loc(column)]), spec
                )
                if violation and (row, column) not in reported:
                    reports.append(
                        self._record(
                            operation,
                            X,
                            row,
                            column,
                            None,
                            "flagged" if operation == "detect" else "unresolved",
                            "Unresolved schema violation: " + violation,
                            [],
                        )
                    )
        return result, reports

    def _categories(self, result: pd.DataFrame) -> tuple:
        reports, pending, unseen = [], {}, set()
        visible = [c for c in result.columns if c not in self._excluded]
        records = [
            {c: _scalar(v) for c, v in zip(visible, row)}
            for row in result[visible].itertuples(index=False, name=None)
        ]
        for column, mapping in self.category_mappings_.items():
            for row, original in enumerate(result[column].tolist()):
                if _scalar(original) is None:
                    continue
                key = _key(original)
                if key in mapping:
                    if _key(mapping[key]) == key:
                        continue
                    entry = self._record(
                        "categories",
                        result,
                        row,
                        column,
                        mapping[key],
                        "applied" if self.mode == "apply" else "proposed",
                        "Independently verified training category mapping",
                        [{"column": column, "value": _scalar(original)}],
                        "verified",
                        engine="python",
                    )
                    reports.append(entry)
                    pending.setdefault(row, []).append(entry)
                elif key in self._category_suggestions[column]:
                    suggestion = self._category_suggestions[column][key]
                    reports.append(
                        self._record(
                            "categories",
                            result,
                            row,
                            column,
                            suggestion["proposed"],
                            "review_required",
                            suggestion["reason"],
                            suggestion["evidence"],
                            "unverified",
                        )
                    )
                elif self.unseen_categories == "suggest":
                    unseen.add(row)
                else:
                    reports.append(
                        self._record(
                            "categories",
                            result,
                            row,
                            column,
                            None,
                            "unresolved",
                            "No validated training mapping for category",
                            [],
                        )
                    )
        self._commit_transactions(result, pending, records)
        if unseen:
            positions = sorted(unseen)
            category_schema = {c: self.schema_[c] for c in self.category_mappings_}
            # Fixed vocabulary and verification; no new mapping is learned.
            cleaned, entries = self._execute(result.iloc[positions], "categories", category_schema)
            for entry in entries:
                if entry["row_position"] is not None:
                    entry["row_position"] = positions[entry["row_position"]]
            reports.extend(entries)
            if self.mode == "apply":
                for local, position in enumerate(positions):
                    for column in category_schema:
                        value = cleaned.iat[local, cleaned.columns.get_loc(column)]
                        if _key(value) != _key(
                            result.iat[position, result.columns.get_loc(column)]
                        ):
                            result[column] = result[column].astype(object)
                            result.iat[position, result.columns.get_loc(column)] = value
        return result, reports

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Clean without learning new category mappings; expose report_ afterwards."""
        check_is_fitted(self, ["schema_", "feature_names_in_"])
        self._frame(X)
        if list(X.columns) != self._columns:
            raise ValueError("Input columns and order must match fitted data")
        result, reports = X.copy(deep=True), []
        for operation in self.operations:
            if operation != "categories":
                result, entries = self._execute(result, operation, self.schema_)
                reports.extend(entries)
                continue
            result, entries = self._categories(result)
            reports.extend(entries)
        changed_columns = {r["column"] for r in reports if r["status"] == "applied"}
        for column, spec in self.schema_.items():
            if (
                column in changed_columns
                and spec["type"] in {"integer", "number"}
                and not any(self._invalid(_scalar(v), spec) for v in result[column])
            ):
                original_values = [_scalar(v) for v in result[column]]
                try:
                    converted = pd.to_numeric(result[column]).astype(
                        "Int64" if spec["type"] == "integer" else "Float64"
                    )
                    # Do not round untouched large integers or overflow a dtype.
                    if all(
                        before == _scalar(after)
                        for before, after in zip(original_values, converted)
                    ):
                        result[column] = converted
                except (OverflowError, TypeError, ValueError):
                    pass  # Retain lossless object values when a dtype cannot represent them.
        for row in range(len(result)):
            context = {
                c: _scalar(result.iat[row, result.columns.get_loc(c)])
                for c in result.columns
                if c not in self._excluded
            }
            for column, spec in self.schema_.items():
                if (
                    context[column] is None
                    and spec.get("missing_policy", self.missing_policy) == "report"
                    and not any(
                        r["row_position"] == row
                        and r["column"] == column
                        and r["status"] in {"flagged", "unresolved", "review_required"}
                        for r in reports
                    )
                ):
                    reports.append(
                        self._record(
                            "missing",
                            result,
                            row,
                            column,
                            None,
                            "flagged" if spec.get("nullable", True) else "unresolved",
                            "Missing value reported by policy; no replacement is inferred. "
                            + (
                                "Schema permits missingness."
                                if spec.get("nullable", True)
                                else "Schema disallows missingness."
                            ),
                            [],
                        )
                    )
                violation = self._invalid(context[column], spec)
                if violation and not any(
                    r["row_position"] == row and r["column"] == column for r in reports
                ):
                    reports.append(
                        self._record(
                            "validation", result, row, column, None, "unresolved", violation, []
                        )
                    )
            for name, column, reason in check_rules(context, self.schema_, self._rules):
                if not any(
                    r["row_position"] == row
                    and r["column"] == column
                    and name in r["reason"]
                    and r["status"] == "flagged"
                    for r in reports
                ):
                    reports.append(
                        self._record(
                            "constraints", result, row, column, None, "flagged", reason, []
                        )
                    )
        self.report_ = pd.DataFrame(reports, columns=REPORT_COLUMNS)
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        if input_features is not None and list(input_features) != self._columns:
            raise ValueError("Feature names must match fitted columns")
        return self.feature_names_in_.copy()


class LLMCategoryNormalizer(LLMDataCleaner):
    """Learn canonical mappings for schema columns with explicit categories."""

    def __init__(
        self,
        backend=None,
        schema=None,
        mode="apply",
        exclude_columns=None,
        constraints=None,
        batch_size=20,
        cache=True,
        unseen_categories="preserve",
        deterministic=None,
        missing_policy="report",
        verify_issues=False,
    ):
        super().__init__(
            backend=backend,
            schema=schema,
            operations=("categories",),
            mode=mode,
            exclude_columns=exclude_columns,
            constraints=constraints,
            batch_size=batch_size,
            cache=cache,
            unseen_categories=unseen_categories,
            deterministic=deterministic,
            missing_policy=missing_policy,
            verify_issues=verify_issues,
        )


class LLMErrorDetector(LLMDataCleaner):
    """Flag contextual errors while leaving input values unchanged."""

    def __init__(
        self,
        backend=None,
        schema=None,
        mode="apply",
        exclude_columns=None,
        constraints=None,
        batch_size=20,
        cache=True,
        unseen_categories="preserve",
        deterministic=None,
        missing_policy="report",
        verify_issues=False,
    ):
        super().__init__(
            backend=backend,
            schema=schema,
            operations=("detect",),
            mode=mode,
            exclude_columns=exclude_columns,
            constraints=constraints,
            batch_size=batch_size,
            cache=cache,
            unseen_categories=unseen_categories,
            deterministic=deterministic,
            missing_policy=missing_policy,
            verify_issues=verify_issues,
        )


class LLMValueRepairer(LLMDataCleaner):
    """Propose or apply corrections citing visible evidence in the same row."""

    def __init__(
        self,
        backend=None,
        schema=None,
        mode="apply",
        exclude_columns=None,
        constraints=None,
        batch_size=20,
        cache=True,
        unseen_categories="preserve",
        deterministic=None,
        missing_policy="report",
        verify_issues=False,
    ):
        super().__init__(
            backend=backend,
            schema=schema,
            operations=("repair",),
            mode=mode,
            exclude_columns=exclude_columns,
            constraints=constraints,
            batch_size=batch_size,
            cache=cache,
            unseen_categories=unseen_categories,
            deterministic=deterministic,
            missing_policy=missing_policy,
            verify_issues=verify_issues,
        )


class LLMFormatNormalizer(LLMDataCleaner):
    """Interpret irregular values and normalize their existing information."""

    def __init__(
        self,
        backend=None,
        schema=None,
        mode="apply",
        exclude_columns=None,
        constraints=None,
        batch_size=20,
        cache=True,
        unseen_categories="preserve",
        deterministic=None,
        missing_policy="report",
        verify_issues=False,
    ):
        super().__init__(
            backend=backend,
            schema=schema,
            operations=("formats",),
            mode=mode,
            exclude_columns=exclude_columns,
            constraints=constraints,
            batch_size=batch_size,
            cache=cache,
            unseen_categories=unseen_categories,
            deterministic=deterministic,
            missing_policy=missing_policy,
            verify_issues=verify_issues,
        )
