"""Escaped scenario dashboard with per-function scores and inspectable artifacts."""

from __future__ import annotations

import html
import json

import pandas as pd


def render(summary: dict) -> str:
    def percent(value) -> str:
        return "n/a" if value is None else f"{value:.1%}"

    def metric_summary(metrics: dict) -> str:
        if "cells" in metrics:
            c, m = metrics["cells"]["counts"], metrics["cells"]["metrics"]
            return (
                f"Repairs {c['correct_repairs']}/{c['repairable_cells']}; "
                f"detection precision {percent(m['detection_precision'])}, recall {percent(m['detection_recall'])}; "
                f"false edits {c['false_edits']}"
            )
        if "identity_pairs" in metrics:
            m = metrics["identity_pairs"]
            return (
                f"Same-entity precision {percent(m['same_entity']['precision'])}, recall {percent(m['same_entity']['recall'])}; "
                f"unverified responses {m['unverified_responses']}"
            )
        if "hidden_value_reconstruction" in metrics:
            m = metrics["hidden_value_reconstruction"]
            return f"Hidden originals matched {percent(m['exact_rate'])}; MAE {m['mae'] if m['mae'] is not None else 'n/a'}"
        for key in ("normalized_pairs", "attention"):
            if key in metrics:
                m = metrics[key]
                return f"Precision {percent(m['precision'])}, recall {percent(m['recall'])}; false alerts {m['fp']}, misses {m['fn']}"
        return "See functional checks and artifacts"

    def table(rows: list) -> str:
        return (
            '<div class="scroll">'
            + pd.DataFrame(rows).to_html(index=False, escape=True, border=0)
            + "</div>"
        )

    cases = summary["cases"]
    rescore_note = (
        (
            "<p><strong>Rescored saved outputs; no new inference.</strong> "
            + html.escape(summary["rescoring"]["reason"])
            + ' <a href="manifest-inference.json">Original inference manifest</a></p>'
        )
        if summary.get("rescoring")
        else ""
    )
    overview = table(
        [
            {
                "Scenario": r["id"],
                "Function(s)": ", ".join(r["covers"]),
                "Execution": r["status"],
                "Functional checks": r["functional_status"],
                "Quality targets": r["quality_status"],
                "Measured result": metric_summary(r.get("metrics", {})),
                "HTTP requests": r["http_attempts"],
            }
            for r in cases
        ]
    )
    body = []
    for case in cases:
        ident = html.escape(case["id"], quote=True)
        links = " · ".join(
            f'<a href="cases/{ident}/{name}">{name}</a>'
            for name in (
                "input.csv",
                "expected.csv",
                "actual.csv",
                "findings.csv",
                "labels.json",
                "result.json",
            )
            if name in case.get("artifacts", [])
        )
        details = html.escape(json.dumps(case, indent=2, ensure_ascii=False, allow_nan=False))
        preview = table(case["preview"]) if case.get("preview") else ""
        body.append(
            f"<section><h2>{ident}</h2><p>{html.escape(case.get('note', ''))}</p>"
            f"<p>{links}</p><pre>{html.escape(json.dumps(case.get('metrics', {}), indent=2))}</pre>"
            f"<details><summary>Input / expected / actual preview (first five rows)</summary>{preview}</details>"
            f"<details><summary>Checks, failures and provenance</summary><pre>{details}</pre></details></section>"
        )
    coverage = table([{"Function": name, **data} for name, data in summary["coverage"].items()])
    return (
        """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Full cleaning scenario</title>
<link rel="icon" href="data:,"><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:1200px;margin:40px auto;padding:0 20px;color:#17232c}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:8px;border-bottom:1px solid #ccd5da;vertical-align:top;overflow-wrap:anywhere}
th{background:#eef3f5}.scroll{overflow:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f4f5;padding:16px}
th:nth-child(3),td:nth-child(3){min-width:80px}
section{margin-top:40px}a{color:#185c88}summary{cursor:pointer}
</style></head><body><h1>Full cleaning scenario</h1>
<p>Functional checks test whether an operation follows its policy. Quality scores test whether its
decisions match local ground truth. A correct median can still differ from the missing original;
a correct statistical rule can flag a valid rare value. No combined “overall accuracy” is claimed.</p>"""
        + f"<p><strong>Mode: {'LIVE LLM' if summary['live'] else 'OFFLINE — model quality not measured'}</strong>. "
        f"Completed: {summary['completed_cases']}; skipped: {summary['skipped_cases']}; "
        f"errors: {summary['error_cases']}. Fixtures are synthetic development examples, not broad generalization evidence.</p>"
        + rescore_note
        + "<h2>Scenario results</h2>"
        + overview
        + "<h2>Function coverage</h2>"
        + coverage
        + "<p>Transport, fallback, rate limits, output-limit recovery and row-reference attacks are covered by "
        "the offline automated suite when enabled. “Passed” coverage does not mean universally accurate cleaning.</p>"
        + '<p><a href="summary.json">Complete JSON</a> · <a href="results.csv">Results CSV</a> · '
        '<a href="manifest.json">Frozen code and fixture hashes</a> · <a href="unit-tests.txt">Automated test log</a></p>'
        + "".join(body)
        + "</body></html>"
    )
