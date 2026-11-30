"""Compose local quality stages around semantic cleaning without changing row count."""

from __future__ import annotations

import copy

import pandas as pd

from ._data import REPORT_COLUMNS
from .duplicates import DuplicateDetector, LLMDuplicateReviewer
from .quality import (
    ColumnProfiler,
    ConsistencyChecker,
    MissingValueNormalizer,
    OptionalImputer,
    StatisticalOutlierDetector,
    TextCleaner,
    finding,
)

DEFAULTS = {
    "text_cleanup": "basic",
    "roles": {},
    "missing_markers": {},
    "duplicate_columns": None,
    "outliers": "iqr",
    "outlier_columns": None,
    "outlier_threshold": None,
    "sum_rules": [],
    "near_duplicates": False,
    "near_duplicate_columns": None,
    "near_duplicate_threshold": 0.9,
    "near_duplicate_limit": 25,
    "imputation": {},
    "fill_values": {},
}


class QualityStages:
    def __init__(self, source: pd.DataFrame, excluded: list, options, mode: str):
        if options is not True and options is not False and not isinstance(options, dict):
            raise ValueError("quality must be boolean or a settings object")
        self.enabled = options is not False
        if isinstance(options, dict) and set(options) - set(DEFAULTS):
            raise ValueError("Unknown quality option")
        self.options = {
            **copy.deepcopy(DEFAULTS),
            **copy.deepcopy(options if isinstance(options, dict) else {}),
        }
        self.excluded, self.mode = list(excluded), mode
        self.cell_reports, self.quality_reports = [], []
        self.profile = {}
        self.duplicates = pd.DataFrame(
            columns=["group_id", "kind", "row_position", "row_index", "status", "reason"]
        )
        self.near_duplicates = pd.DataFrame(
            columns=[
                "pair_id",
                "left_row",
                "right_row",
                "similarity",
                "decision",
                "reason",
                "verification",
                "action",
            ]
        )
        self.summary = {"enabled": self.enabled}
        if not self.enabled:
            return
        o = self.options
        if o["text_cleanup"] not in {"off", "basic", "spaces"} or o["outliers"] not in {
            "off",
            "iqr",
            "mad",
        }:
            raise ValueError("Invalid text cleanup or outlier setting")
        if not isinstance(o["near_duplicates"], bool):
            raise ValueError("near_duplicates must be boolean")
        for key in ("roles", "missing_markers", "imputation", "fill_values"):
            if not isinstance(o[key], dict):
                raise ValueError("Quality mappings must be JSON objects")
        self.before = ColumnProfiler(roles=o["roles"], exclude_columns=excluded).fit(source)
        # Validate configured selectors and policies before any inference/output.
        TextCleaner(roles=o["roles"], exclude_columns=excluded, mode=mode).fit(source)
        MissingValueNormalizer(
            markers=o["missing_markers"], exclude_columns=excluded, mode=mode
        ).fit(source)
        DuplicateDetector(columns=o["duplicate_columns"], exclude_columns=excluded).fit(source)
        if o["outliers"] != "off":
            StatisticalOutlierDetector(
                columns=o["outlier_columns"],
                exclude_columns=excluded,
                method=o["outliers"],
                threshold=o["outlier_threshold"],
                roles=o["roles"],
            ).fit(source)
        ConsistencyChecker(rules=o["sum_rules"], exclude_columns=excluded).fit(source)
        # Strategies validated structurally here; statistics use cleaned training values later.
        if any(
            c not in self.before.roles_ or s not in {"median", "most_frequent", "constant"}
            for c, s in o["imputation"].items()
        ):
            raise ValueError("Invalid imputation columns or strategy")
        if any(o["roles"].get(c) == "identifier" for c in o["imputation"]):
            raise ValueError("Identifiers must not be statistically imputed")
        if any(s == "constant" and c not in o["fill_values"] for c, s in o["imputation"].items()):
            raise ValueError("Constant imputation needs fill_values")
        LLMDuplicateReviewer(
            columns=o["near_duplicate_columns"] or o["duplicate_columns"],
            exclude_columns=excluded,
            threshold=o["near_duplicate_threshold"],
            max_pairs=o["near_duplicate_limit"],
        ).fit(source)

    def prepare(self, frame: pd.DataFrame, schema: dict) -> pd.DataFrame:
        if not self.enabled or self.options["text_cleanup"] == "off":
            return frame.copy(deep=True)
        roles = (
            ColumnProfiler(
                roles=self.options["roles"], schema=schema, exclude_columns=self.excluded
            )
            .fit(frame)
            .roles_
        )
        cleaner = TextCleaner(
            roles=roles,
            exclude_columns=self.excluded,
            mode=self.mode,
            collapse_spaces=self.options["text_cleanup"] == "spaces",
        )
        result = cleaner.fit_transform(frame)
        self.cell_reports.append(cleaner.report_)
        return result

    def normalize_missing(self, frame: pd.DataFrame, schema: dict) -> pd.DataFrame:
        if not self.enabled:
            return frame
        markers = {c: s["missing_values"] for c, s in schema.items() if "missing_values" in s}
        markers.update(self.options["missing_markers"])
        normalizer = MissingValueNormalizer(
            markers=markers, exclude_columns=self.excluded, mode=self.mode
        )
        result = normalizer.fit_transform(frame)
        applied = normalizer.report_.status.isin(["applied", "proposed"])
        cell_report = normalizer.report_.loc[applied].copy()
        inferred = ~cell_report.column.isin(self.options["missing_markers"])
        cell_report.loc[inferred, "verification"] = "inferred"
        self.cell_reports.append(cell_report)
        self.quality_reports.append(normalizer.report_.loc[~applied])
        return result

    def finish(
        self, frame: pd.DataFrame, schema: dict, backend, inferred_sum_rules=None
    ) -> pd.DataFrame:
        if not self.enabled:
            return frame
        o = self.options
        observed = frame
        if o["imputation"]:
            imputer = OptionalImputer(
                strategies=o["imputation"],
                fill_values=o["fill_values"],
                schema=schema,
                roles=o["roles"],
                exclude_columns=self.excluded,
                mode=self.mode,
            )
            frame = imputer.fit_transform(frame)
            self.cell_reports.append(imputer.report_)
        profiler = ColumnProfiler(
            roles=o["roles"], schema=schema, exclude_columns=self.excluded
        ).fit(frame)
        self.profile = {"before": self.before.profile_, "after": profiler.profile_}
        for c, stats in profiler.profile_["columns"].items():
            if stats["empty"] or stats["constant"]:
                self.quality_reports.append(
                    pd.DataFrame(
                        [
                            finding(
                                "structure",
                                frame,
                                None,
                                c,
                                None,
                                "flagged",
                                "All values missing"
                                if stats["empty"]
                                else "Constant observed column; may be legitimate",
                                "structural",
                            )
                        ],
                        columns=REPORT_COLUMNS,
                    )
                )
        detector = DuplicateDetector(
            columns=o["duplicate_columns"],
            exclude_columns=self.excluded,
            roles=profiler.roles_,
            schema=schema,
        )
        detector.fit_transform(frame)
        self.duplicates = detector.report_
        outlier_count = 0
        if o["outliers"] != "off":
            outliers = StatisticalOutlierDetector(
                columns=o["outlier_columns"],
                exclude_columns=self.excluded,
                roles=profiler.roles_,
                schema=schema,
                method=o["outliers"],
                threshold=o["outlier_threshold"],
            )
            outliers.fit(observed)
            outliers.transform(frame)
            self.quality_reports.append(outliers.report_)
            outlier_count = len(outliers.report_)
            self.profile["outlier_bounds"] = outliers.bounds_
        configured_names = {r["name"] for r in o["sum_rules"]}
        inferred_rules = [
            r for r in (inferred_sum_rules or []) if r.get("name") not in configured_names
        ]
        checker = ConsistencyChecker(
            rules=[*inferred_rules, *o["sum_rules"]], schema=schema, exclude_columns=self.excluded
        )
        checker.fit_transform(frame)
        if inferred_rules and not checker.report_.empty:
            checker.report_.loc[
                checker.report_.reason.str.split(":")
                .str[0]
                .isin({r["name"] for r in inferred_rules}),
                "verification",
            ] = "inferred_rule"
        self.quality_reports.append(checker.report_)
        if o["near_duplicates"]:
            reviewer = LLMDuplicateReviewer(
                backend=backend,
                columns=o["near_duplicate_columns"] or o["duplicate_columns"],
                exclude_columns=self.excluded,
                threshold=o["near_duplicate_threshold"],
                max_pairs=o["near_duplicate_limit"],
            )
            reviewer.fit_transform(frame)
            self.near_duplicates = reviewer.report_
            self.summary["near_duplicate_limit_reached"] = reviewer.candidate_limit_reached_
        self.summary.update(
            {
                "duplicate_groups": len(detector.groups_),
                "duplicate_member_findings": len(self.duplicates),
                "outlier_candidates": outlier_count,
                "near_duplicate_pairs": len(self.near_duplicates),
                "imputed_cells": sum(
                    int(r.query('operation == "imputation" and status == "applied"').shape[0])
                    for r in self.cell_reports
                ),
                "row_action": "preserve",
                "accuracy": "Structural/statistical/duplicate accuracy is not measured by cell-repair labels",
            }
        )
        return frame

    def save(self, destination) -> None:
        if not self.enabled:
            return
        import json

        (destination / "quality_profile.json").write_text(
            json.dumps(self.profile, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        reports = pd.DataFrame(
            [record for report in self.quality_reports for record in report.to_dict("records")],
            columns=REPORT_COLUMNS,
        )
        reports.to_csv(destination / "quality_findings.csv", index=False)
        self.duplicates.to_csv(destination / "duplicates.csv", index=False)
        self.near_duplicates.to_csv(destination / "near_duplicates.csv", index=False)
