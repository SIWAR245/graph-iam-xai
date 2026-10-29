from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from explain import xai_metrics

PROPOSED = "gat_L5"
FAMILIES = ("wildcard_action", "wildcard_resource", "missing_condition", "cross_assume", "passrole_lambda", "combined")
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
CONFIG_LABELS = {
    "gat_L5": "GAT, L=5, evidence head (selected)",
    "main": "GAT, L=3, evidence head (thesis Experiment 1 setting)",
    "rgcn_L5": "R-GCN, L=5, evidence head",
    "gcn_L5": "GCN (relation-agnostic), L=5",
    "gat_L5_beta0": "GAT, L=5, no evidence head",
    "gat_L5_no_semantic_links": "GAT, L=5, no assumes/passes links",
    "gat_L5_no_features": "GAT, L=5, no structural features",
    "deepsets_policy": "DeepSets over the policy's statements (no graph)",
    "gat_L5_policy_subgraph": "GAT, L=5, designated-policy subgraph only",
    "rgcn": "R-GCN, L=3",
    "gcn": "GCN, L=3",
    "sage": "Relational GraphSAGE, L=3",
    "gat_beta0": "GAT, L=3, no evidence head",
    "gat_L2": "GAT, L=2",
}


def _stats(values: list[float]) -> dict[str, float | None]:
    values = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not values:
        return {"mean": None, "std": None, "ci95": None, "n": 0}
    m = mean(values)
    s = stdev(values) if len(values) > 1 else 0.0
    half = T_975.get(len(values) - 1, 1.96) * s / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return {"mean": round(m, 4), "std": round(s, 4), "ci95": round(half, 4), "n": len(values)}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _runs(root: Path) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    for report in sorted(root.glob("*/seed_*/training_report.json")):
        grouped[report.parent.parent.name].append(report.parent)
    return grouped


def _calibration(explanations: list[dict[str, Any]], bins: int = 10) -> dict[str, float]:
    """Expected calibration error (equal-width bins) and Brier score."""
    probabilities = [float(e["model_probability"]) for e in explanations]
    labels = [1 if e["oracle_families"] else 0 for e in explanations]
    total = len(probabilities)
    ece = 0.0
    for b in range(bins):
        low, high = b / bins, (b + 1) / bins
        members = [i for i, p in enumerate(probabilities) if (low <= p < high) or (b == bins - 1 and p == 1.0)]
        if members:
            confidence = sum(probabilities[i] for i in members) / len(members)
            accuracy = sum(labels[i] for i in members) / len(members)
            ece += len(members) / total * abs(confidence - accuracy)
    brier = sum((p - y) ** 2 for p, y in zip(probabilities, labels)) / total
    return {"ece": round(ece, 4), "brier_from_scores": round(brier, 4)}


def _family_group(record: dict[str, Any]) -> str:
    families = record["oracle_families"]
    return "none" if not families else (families[0] if len(families) == 1 else "combined")


def _fmt(stat: dict[str, Any], digits: int = 3) -> str:
    if stat["mean"] is None:
        return "--"
    return f"{stat['mean']:.{digits}f} $\\pm$ {stat['std']:.{digits}f}"


def summarise(root: Path) -> dict[str, Any]:
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    grouped = _runs(root)
    detection_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    xai_rows: list[dict[str, Any]] = []
    posthoc_rows: list[dict[str, Any]] = []
    for config, run_dirs in sorted(grouped.items()):
        for run_dir in run_dirs:
            seed = int(run_dir.name.removeprefix("seed_"))
            report = json.loads((run_dir / "training_report.json").read_text(encoding="utf-8"))
            for split in ("validation", "test_iid", "test_ood"):
                metrics = report[split] if split == "validation" else report[split]["policy_metrics"]
                cm = metrics["confusion_matrix"]
                detection_rows.append(
                    {
                        "config": config, "seed": seed, "split": split,
                        "precision": metrics["precision"], "recall": metrics["recall"], "f1": metrics["f1"],
                        "roc_auc": metrics.get("roc_auc"), "average_precision": metrics.get("average_precision"),
                        "brier": metrics["brier_score"], "threshold": metrics["threshold"],
                        "tp": cm["tp"], "fp": cm["fp"], "fn": cm["fn"], "tn": cm["tn"],
                        "best_epoch": report["best_epoch"], "epochs_completed": report["epochs_completed"],
                        "training_seconds": report.get("training_seconds"), "parameters": report.get("parameters"),
                    }
                )
                if split != "validation":
                    for family, values in report[split]["designated_policy_by_scenario"].items():
                        if family == "none":
                            coverage_rows.append({"config": config, "seed": seed, "split": split, "family": family, "support": values["support"], "false_alerts": values["false_alerts"], "coverage": None})
                        else:
                            coverage_rows.append({"config": config, "seed": seed, "split": split, "family": family, "support": values["support"], "false_alerts": values["false_alerts"], "coverage": round(values["detected_risks"] / values["support"], 4)})
            for split in ("test_iid", "test_ood"):
                path = run_dir / f"{split}_xai.json"
                if path.exists():
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    calibration = _calibration(payload["explanations"])
                    for row in detection_rows:
                        if row["config"] == config and row["seed"] == seed and row["split"] == split:
                            row.update(calibration)
                    metrics = xai_metrics(payload["explanations"])
                    xai_rows.extend(_xai_rows(config, seed, split, "evidence_head", metrics))
                for method in ("saliency", "gnnexplainer"):
                    path = run_dir / f"{split}_posthoc_{method}.json"
                    if path.exists():
                        payload = json.loads(path.read_text(encoding="utf-8"))
                        rows = _xai_rows(config, seed, split, method, payload["xai_metrics"])
                        for row in rows:
                            row["sampled_max_per_group"] = payload.get("sampled_max_per_group")
                            row["mean_seconds_per_explained_alert"] = payload.get("mean_seconds_per_explained_alert")
                        posthoc_rows.extend(rows)
    _write_csv(out / "detection_runs.csv", detection_rows)
    _write_csv(out / "family_coverage_runs.csv", coverage_rows)
    _write_csv(out / "xai_family_runs.csv", xai_rows)
    _write_csv(out / "posthoc_runs.csv", posthoc_rows)

    detection_summary = _aggregate(detection_rows, ("config", "split"), ("precision", "recall", "f1", "roc_auc", "average_precision", "brier", "ece", "threshold", "fn", "fp", "best_epoch", "training_seconds"))
    coverage_summary = _aggregate(coverage_rows, ("config", "split", "family"), ("coverage", "false_alerts"))
    xai_summary = _aggregate(xai_rows, ("config", "split", "method", "group"), XAI_METRICS)
    posthoc_summary = _aggregate(posthoc_rows, ("config", "split", "method", "group"), XAI_METRICS + ("mean_seconds_per_explained_alert",))
    _write_csv(out / "detection_summary.csv", _flatten(detection_summary))
    _write_csv(out / "family_coverage_summary.csv", _flatten(coverage_summary))
    _write_csv(out / "xai_family_summary.csv", _flatten(xai_summary))
    _write_csv(out / "posthoc_summary.csv", _flatten(posthoc_summary))
    (out / "detection_table.tex").write_text(_detection_latex(detection_summary), encoding="utf-8")
    (out / "family_coverage_table.tex").write_text(_coverage_latex(coverage_summary), encoding="utf-8")
    (out / "xai_family_table.tex").write_text(_xai_latex(xai_summary), encoding="utf-8")
    return {"configs": sorted(grouped), "runs": {key: len(value) for key, value in grouped.items()}}


XAI_METRICS = (
    "detection_coverage", "xai_f1_detected", "xai_f1_end_to_end", "exact_mask_recovery_rate",
    "faithfulness_drop", "faithfulness_keep_probability", "faithfulness_no_positive_drop_rate",
    "selected_fraction", "detected_without_selected_evidence", "support",
)


def _xai_rows(config: str, seed: int, split: str, method: str, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    groups = {**{family: metrics["by_family"][family] for family in FAMILIES}, "single_family": metrics["by_composition"]["single_family"], "all_risks": metrics}
    for group, values in groups.items():
        faithfulness = values["counterfactual_faithfulness"]
        evaluated = faithfulness["evaluated_explanations"]
        rows.append(
            {
                "config": config, "seed": seed, "split": split, "method": method, "group": group,
                "support": values["risk_policies"],
                "detection_coverage": values["detection_coverage"],
                "xai_f1_detected": values["conditional_on_detected_risks"]["f1"],
                "xai_f1_end_to_end": values["end_to_end_with_missed_alerts_as_empty_explanations"]["f1"],
                "exact_mask_recovery_rate": values["exact_mask_recovery_rate"],
                "detected_without_selected_evidence": values["detected_without_selected_evidence"],
                "faithfulness_drop": faithfulness["mean_probability_drop_after_removal"] if evaluated else None,
                "faithfulness_keep_probability": faithfulness["mean_probability_with_selected_statements_only"] if evaluated else None,
                "faithfulness_no_positive_drop_rate": faithfulness["no_positive_drop_rate"] if evaluated else None,
                "selected_fraction": faithfulness["mean_selected_statement_fraction"] if evaluated else None,
            }
        )
    none = metrics["by_family"]["none"]
    rows.append({"config": config, "seed": seed, "split": split, "method": method, "group": "none", "support": none["safe_policies"], "false_alert_rate": none["false_alert_rate"]})
    return rows


def _aggregate(rows: list[dict[str, Any]], keys: tuple[str, ...], metrics: tuple[str, ...]) -> dict[tuple, dict[str, Any]]:
    grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    result = {}
    for key, members in grouped.items():
        result[key] = {"keys": dict(zip(keys, key)), "seeds": len(members), **{metric: _stats([member.get(metric) for member in members]) for metric in metrics}}
    return result


def _flatten(summary: dict[tuple, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for entry in summary.values():
        row = dict(entry["keys"])
        row["seeds"] = entry["seeds"]
        for name, value in entry.items():
            if isinstance(value, dict) and "mean" in value:
                row[f"{name}_mean"] = value["mean"]
                row[f"{name}_std"] = value["std"]
                row[f"{name}_ci95"] = value["ci95"]
        rows.append(row)
    return rows


def _order(configs) -> list[str]:
    order = list(CONFIG_LABELS)
    return sorted(configs, key=lambda c: order.index(c) if c in order else 99)


def _detection_latex(summary) -> str:
    configs = _order({key[0] for key in summary})
    lines = [r"\begin{tabular}{llccccc}", r"\toprule", r"Configuration & Split & Precision & Recall & F1 & ROC-AUC & AP \\", r"\midrule"]
    for config in configs:
        for split, label in (("test_iid", "IID"), ("test_ood", "OOD")):
            entry = summary.get((config, split))
            if not entry:
                continue
            lines.append(f"{CONFIG_LABELS.get(config, config)} & {label} & {_fmt(entry['precision'])} & {_fmt(entry['recall'])} & {_fmt(entry['f1'])} & {_fmt(entry['roc_auc'])} & {_fmt(entry['average_precision'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _coverage_latex(summary) -> str:
    configs = _order({key[0] for key in summary})
    lines = [r"\begin{tabular}{l" + "c" * len(FAMILIES) + "}", r"\toprule", "Configuration (OOD) & " + " & ".join(f.replace("_", r"\_") for f in FAMILIES) + r" \\", r"\midrule"]
    for config in configs:
        cells = []
        for family in FAMILIES:
            entry = summary.get((config, "test_ood", family))
            cells.append(_fmt(entry["coverage"], 2) if entry else "--")
        lines.append(f"{CONFIG_LABELS.get(config, config)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _xai_latex(summary) -> str:
    lines = [r"\begin{tabular}{lccccc}", r"\toprule", r"Family (OOD) & Coverage & XAI F1 (detected) & Exact mask & Faithfulness drop & Selected fraction \\", r"\midrule"]
    for family in (*FAMILIES, "all_risks"):
        entry = summary.get((PROPOSED, "test_ood", "evidence_head", family))
        if not entry:
            continue
        lines.append(
            f"{family.replace('_', chr(92) + '_')} & {_fmt(entry['detection_coverage'], 2)} & {_fmt(entry['xai_f1_detected'], 2)} & "
            f"{_fmt(entry['exact_mask_recovery_rate'], 2)} & {_fmt(entry['faithfulness_drop'], 2)} & {_fmt(entry['selected_fraction'], 3)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("artifacts/experiment_3"))
    args = parser.parse_args()
    print(json.dumps(summarise(args.root), indent=2))


if __name__ == "__main__":
    main()
