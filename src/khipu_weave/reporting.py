"""Readable, self-contained HTML audit reports; dataset values are escaped."""

from __future__ import annotations

import html
import json

import pandas as pd


def render_report(
    summary: dict,
    plan: dict,
    source: pd.DataFrame,
    cleaned: pd.DataFrame,
    changes: pd.DataFrame,
    findings: pd.DataFrame,
) -> str:
    """Render a bounded preview; complete cell findings remain in CSV files."""

    def table(frame: pd.DataFrame, limit: int = 100) -> str:
        return frame.head(limit).to_html(index=False, escape=True, border=0)

    def code(value: dict) -> str:
        return "<pre>" + html.escape(json.dumps(value, indent=2, ensure_ascii=False)) + "</pre>"

    accuracy = summary["accuracy"]

    def details(title: str, value: dict) -> str:
        return "<details><summary>" + html.escape(title) + "</summary>" + code(value) + "</details>"

    overview = pd.DataFrame(
        [
            {"Measure": "Status", "Result": summary["status"]},
            {"Measure": "Rows processed", "Result": summary["input"]["rows"]},
            {"Measure": "Mode", "Result": summary["mode"]},
            {
                "Measure": "Local rule execution",
                "Result": "enabled" if summary.get("deterministic_execution") else "disabled",
            },
            {"Measure": "Missing-value policy", "Result": summary.get("missing_policy", "report")},
            {"Measure": "Final changed cells", "Result": summary["final_changed_cells"]},
            {
                "Measure": "Maximum HTTP requests per minute",
                "Result": summary.get("max_requests_per_minute") or "Managed by custom backend",
            },
            {"Measure": "Findings by status", "Result": json.dumps(summary["finding_statuses"])},
            {
                "Measure": "API attempts (including retries)",
                "Result": summary["usage"]["http_attempts"]
                if summary["usage"]["http_attempts"] is not None
                else "Not available for injected backend",
            },
            {"Measure": "Model switches", "Result": len(summary["usage"]["switches"])},
            {"Measure": "Accuracy", "Result": accuracy["status"].replace("_", " ")},
        ]
    )
    plan_rows = pd.DataFrame(
        [
            {
                "Column": column,
                "Type": spec["type"],
                "Unit": spec.get("unit", ""),
                "Categories": spec.get("categories", ""),
                "Aliases": spec.get("aliases", ""),
                "Repair sources": spec.get("source_columns", ""),
                "Role": spec.get("role", ""),
                "Missing markers": spec.get("missing_values", ""),
            }
            for column, spec in plan["schema"].items()
        ]
    )
    evaluation = (
        table(
            pd.DataFrame(
                [
                    {
                        "Metric": name.replace("_", " "),
                        "Value": f"{value:.1%}" if value is not None else "Not applicable",
                    }
                    for name, value in accuracy["evaluation"]["metrics"].items()
                ]
            )
        )
        + details("Evaluation counts and definitions", accuracy["evaluation"])
        if accuracy["status"] == "measured"
        else "<p>Accuracy was not measured: no externally verified answers were supplied. "
        "A valid type or a verified conversion does not establish semantic correctness.</p>"
    )
    quality = summary.get("quality", {})
    quality_section = (
        (
            "<h2>Data quality</h2><p>Duplicates and statistical outliers are candidates for review; "
            "rows are preserved. Their accuracy is not established by cell-repair labels. "
            "Imputation entries are estimates, not recovered facts.</p>"
            + table(
                pd.DataFrame(
                    [{"Measure": k.replace("_", " "), "Result": str(v)} for k, v in quality.items()]
                )
            )
            + '<p><a href="quality_findings.csv">Quality findings</a> · '
            '<a href="duplicates.csv">Duplicate groups</a> · '
            '<a href="near_duplicates.csv">Near-duplicate review</a> · '
            '<a href="quality_profile.json">Column profiles and fitted outlier bounds</a></p>'
        )
        if quality.get("enabled")
        else ""
    )
    return (
        """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>Cleaning run report</title><style>
body{font:16px/1.5 system-ui,sans-serif;color:#17232c;max-width:1100px;margin:40px auto;padding:0 20px}
h1,h2{line-height:1.2}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f4f5;padding:16px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;vertical-align:top;padding:8px;border-bottom:1px solid #ccd5da;max-width:400px;overflow-wrap:anywhere}
th{background:#eef3f5}a{color:#185c88}details{margin:16px 0}summary{cursor:pointer}
</style></head><body><h1>Cleaning run report</h1>
<p>This run cleans one supplied dataset; it is not a train/test prediction experiment.
The input file was preserved. See CSV files for full findings beyond these previews.</p>
<h2>Run summary</h2>"""
        + table(overview)
        + details("Full run metadata and usage", summary)
        + """
<h2>Accuracy evaluation</h2>"""
        + evaluation
        + quality_section
        + """
<h2>Learned plan</h2><p>Inferred categories, aliases, units and relationships are model
hypotheses. “Verified” checks support a representation or declared mapping;
“inferred” marks semantic rules or source authorization learned from the LLM.
Neither is a universal correctness guarantee.</p>"""
        + "<p>"
        + html.escape(plan.get("reason", ""))
        + '</p><div class="scroll">'
        + table(plan_rows)
        + "</div>"
        + details("Full declarative plan", plan)
        + """
<h2>Final cell changes</h2><p>First 100 final differences, counted independently of model claims.
A value changed multiple times is listed once with its final value.</p><div class="scroll">"""
        + table(changes)
        + """</div>
<h2>Operation findings</h2><p>First 100 findings. Applied: edited; proposed: no edit;
flagged: suspected problem; review_required: uncertain suggestion; rejected: failed
checks; unresolved: no supported correction. A flag alone is not proof of an error.
The engine column distinguishes Python execution from model proposals. Missing-value
policy flags request review even when the schema allows missingness; they do not
establish a semantic error.</p>
<div class="scroll">"""
        + table(findings)
        + """</div>
<h2>Before / after preview</h2><h3>Original (first 20 rows)</h3><div class="scroll">"""
        + table(source, 20)
        + """</div>
<h3>Cleaned (first 20 rows)</h3><div class="scroll">"""
        + table(cleaned, 20)
        + """</div>
<h2>Full files</h2><ul>"""
        + "".join(
            '<li><a href="' + name + '">' + name + "</a></li>"
            for name in (
                "cleaned.csv",
                "cleaning_plan.json",
                "changes.csv",
                "findings.csv",
                "fit_findings.csv",
                "unresolved.csv",
                "summary.json",
                "requests.json",
            )
        )
        + "</ul></body></html>"
    )
