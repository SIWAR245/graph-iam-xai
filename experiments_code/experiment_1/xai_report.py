"""Produce family-aware XAI reports from completed explanation JSON files.

This post-processing command never trains a model and never changes any
prediction or explanation mask. It only recomputes metrics from the saved
records, then exports a per-seed and multi-seed family report.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from explain import xai_metrics


GROUP_ORDER = ("wildcard_action", "wildcard_resource", "missing_condition", "cross_assume", "passrole_lambda", "combined", "none")
SCOPE_ORDER = ("family", "composition")
SUMMARY_METRICS = (
    "support", "detected_risk_policies", "detection_coverage", "detected_without_selected_evidence",
    "exact_mask_recovery_rate", "complete_evidence_recovery_rate", "xai_f1_detected", "xai_f1_end_to_end",
    "false_alert_rate", "alerts", "alerts_with_nonempty_explanations", "faithfulness_evaluated_explanations",
    "faithfulness_drop", "faithfulness_keep_probability", "faithfulness_selected_fraction", "faithfulness_no_positive_drop_rate",
    "complete_evidence_evaluated_explanations", "complete_evidence_faithfulness_drop", "complete_evidence_no_positive_drop_rate",
    "primary_xai_score",
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _risk_row(seed: int, scope: str, group: str, metrics: dict[str, Any]) -> dict[str, Any]:
    faithfulness = metrics["counterfactual_faithfulness"]
    complete_evidence = faithfulness["complete_evidence_only"]
    if group in {"cross_assume", "combined"}:
        primary_metric = "exact_mask_recovery_rate"
        primary_score = metrics["exact_mask_recovery_rate"]
    elif group in {"wildcard_action", "wildcard_resource", "missing_condition", "passrole_lambda"}:
        primary_metric = "faithfulness_drop"
        primary_score = (
            faithfulness["mean_probability_drop_after_removal"]
            if faithfulness["evaluated_explanations"]
            else None
        )
    else:
        primary_metric = "family_specific"
        primary_score = None
    return {
        "seed": seed,
        "scope": scope,
        "group": group,
        "primary_xai_metric": primary_metric,
        "primary_xai_score": primary_score,
        "support": metrics["risk_policies"],
        "detected_risk_policies": metrics["detected_risk_policies"],
        "detection_coverage": metrics["detection_coverage"],
        "detected_without_selected_evidence": metrics["detected_without_selected_evidence"],
        "exact_mask_recovery_rate": metrics["exact_mask_recovery_rate"],
        "complete_evidence_recovery_rate": metrics["complete_evidence_recovery_rate"],
        "xai_f1_detected": metrics["conditional_on_detected_risks"]["f1"],
        "xai_f1_end_to_end": metrics["end_to_end_with_missed_alerts_as_empty_explanations"]["f1"],
        "faithfulness_evaluated_explanations": faithfulness["evaluated_explanations"],
        "faithfulness_drop": faithfulness["mean_probability_drop_after_removal"],
        "faithfulness_keep_probability": faithfulness["mean_probability_with_selected_statements_only"],
        "faithfulness_selected_fraction": faithfulness["mean_selected_statement_fraction"],
        "faithfulness_no_positive_drop_rate": faithfulness["no_positive_drop_rate"],
        "complete_evidence_evaluated_explanations": complete_evidence["evaluated_explanations"],
        "complete_evidence_faithfulness_drop": complete_evidence["mean_probability_drop_after_removal"],
        "complete_evidence_no_positive_drop_rate": complete_evidence["no_positive_drop_rate"],
    }


def _safe_row(seed: int, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": seed,
        "scope": "family",
        "group": "none",
        "support": metrics["safe_policies"],
        "alerts": metrics["alerts"],
        "false_alert_rate": metrics["false_alert_rate"],
        "alerts_with_nonempty_explanations": metrics["alerts_with_nonempty_explanations"],
    }


def _rows_for_seed(seed: int, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [_risk_row(seed, "family", group, metrics["by_family"][group]) for group in GROUP_ORDER if group != "none"]
    rows.append(_safe_row(seed, metrics["by_family"]["none"]))
    rows.extend(_risk_row(seed, "composition", group, metrics["by_composition"][group]) for group in ("single_family", "combined"))
    return rows


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["scope"], row["group"])].append(row)
    summaries: list[dict[str, Any]] = []
    for (scope, group), values in sorted(grouped.items(), key=lambda item: (SCOPE_ORDER.index(item[0][0]), GROUP_ORDER.index(item[0][1]) if item[0][1] in GROUP_ORDER else 99)):
        entry: dict[str, Any] = {"scope": scope, "group": group, "runs": len(values)}
        primary_metrics = {row["primary_xai_metric"] for row in values if row.get("primary_xai_metric")}
        if len(primary_metrics) == 1:
            entry["primary_xai_metric"] = primary_metrics.pop()
        for metric in SUMMARY_METRICS:
            numbers = [float(row[metric]) for row in values if row.get(metric) not in (None, "")]
            if numbers:
                entry[f"{metric}_mean"] = round(mean(numbers), 4)
                entry[f"{metric}_std"] = round(stdev(numbers), 4) if len(numbers) > 1 else 0.0
        summaries.append(entry)
    return summaries


def _latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{tabular}{lllrrrrrr}",
        r"\hline",
        r"Scope & Group & Primary metric & Primary score & Coverage & XAI F1 & Exact mask & Faithfulness drop & Complete-mask drop \\",
        r"\hline",
    ]
    for row in rows:
        if row["group"] == "none":
            continue
        def value(name: str) -> str:
            result = row.get(f"{name}_mean")
            deviation = row.get(f"{name}_std")
            return "--" if result is None else f"{result:.4f} $\\pm$ {deviation:.4f}"
        def latex_text(text: str) -> str:
            return text.replace("_", r"\_")
        lines.append(
            f"{latex_text(row['scope'])} & {latex_text(row['group'])} & "
            f"{latex_text(row.get('primary_xai_metric', 'not_applicable'))} & {value('primary_xai_score')} & "
            f"{value('detection_coverage')} & {value('xai_f1_end_to_end')} & "
            f"{value('exact_mask_recovery_rate')} & {value('faithfulness_drop')} & "
            f"{value('complete_evidence_faithfulness_drop')} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def generate_report(output_dir: Path, *, refresh_metrics: bool = True) -> dict[str, Any]:
    """Refresh saved metric summaries and write per-family result exports."""
    xai_files = sorted(output_dir.glob("gat_seed_*/test_ood_xai.json"))
    if not xai_files:
        raise FileNotFoundError(f"No completed test_ood_xai.json files found under {output_dir}")
    rows: list[dict[str, Any]] = []
    all_metrics: dict[str, Any] = {}
    for xai_path in xai_files:
        seed = int(xai_path.parent.name.removeprefix("gat_seed_"))
        payload = json.loads(xai_path.read_text(encoding="utf-8"))
        metrics = xai_metrics(payload["explanations"])
        if refresh_metrics:
            payload["metric_protocol"] = "family-aware-counterfactual-reporting-v3"
            payload["xai_metrics"] = metrics
            xai_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        all_metrics[str(seed)] = metrics
        rows.extend(_rows_for_seed(seed, metrics))
    summary = _summary(rows)
    _write_csv(output_dir / "xai_family_runs.csv", rows)
    _write_csv(output_dir / "xai_family_summary.csv", summary)
    (output_dir / "xai_family_summary.tex").write_text(_latex(summary), encoding="utf-8")
    report = {
        "metric_protocol": "family-aware-counterfactual-reporting-v3",
        "input_files": [str(path) for path in xai_files],
        "metrics_by_seed": all_metrics,
        "summary": summary,
    }
    (output_dir / "xai_family_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/final_sweep_xai_v6"))
    parser.add_argument("--no-refresh-metrics", action="store_true", help="do not update xai_metrics inside existing explanation JSON files")
    args = parser.parse_args()
    report = generate_report(args.out, refresh_metrics=not args.no_refresh_metrics)
    print(json.dumps({"seeds": sorted(report["metrics_by_seed"]), "summary": report["summary"], "output": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
