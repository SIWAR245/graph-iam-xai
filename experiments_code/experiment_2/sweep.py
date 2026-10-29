"""Run validation or final multi-seed SAGE/GAT experiments on frozen data."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from baselines import run_baselines
from explain import explain_split
from model import MODEL_NAMES
from train import train


DEFAULT_SEEDS = {"validation": [7, 17, 29], "final": [7, 17, 29, 43, 59]}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model"]), str(row["split"]))].append(row)
    summary: list[dict[str, Any]] = []
    for (model, split), values in sorted(grouped.items()):
        entry: dict[str, Any] = {"model": model, "split": split, "runs": len(values)}
        for metric in (
            "f1", "average_precision", "precision", "recall", "xai_f1_end_to_end", "xai_f1_detected",
            "xai_faithfulness_drop", "xai_selected_statement_fraction", "xai_no_positive_drop_rate",
            "xai_complete_evidence_faithfulness_drop", "xai_complete_evidence_no_positive_drop_rate",
        ):
            numbers = [float(value[metric]) for value in values if value.get(metric) not in (None, "")]
            if numbers:
                entry[f"{metric}_mean"] = round(mean(numbers), 4)
                entry[f"{metric}_std"] = round(stdev(numbers), 4) if len(numbers) > 1 else 0.0
        summary.append(entry)
    return summary


def _latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\hline",
        r"Model & Split & Runs & F1 & AP & XAI F1 (detected) & XAI F1 (end-to-end) \\",
        r"\hline",
    ]
    for row in rows:
        def formatted(metric: str) -> str:
            value = row.get(f"{metric}_mean")
            deviation = row.get(f"{metric}_std")
            return "--" if value is None else f"{value:.4f} $\\pm$ {deviation:.4f}"
        def latex_escape(text: str) -> str:
            return text.replace("_", r"\_")
        lines.append(
            f"{latex_escape(row['model'])} & {latex_escape(row['split'])} & {row['runs']} & "
            f"{formatted('f1')} & {formatted('average_precision')} & "
            f"{formatted('xai_f1_detected')} & {formatted('xai_f1_end_to_end')} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _metric_row(model: str, model_seed: int | str, split: str, metrics: dict[str, Any], xai: dict[str, Any] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "model": model,
        "model_seed": model_seed,
        "split": split,
        "f1": metrics.get("f1"),
        "average_precision": metrics.get("average_precision"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
    }
    if xai is not None:
        row["xai_detection_coverage"] = xai["detection_coverage"]
        row["xai_f1_detected"] = xai["conditional_on_detected_risks"]["f1"]
        row["xai_f1_end_to_end"] = xai["end_to_end_with_missed_alerts_as_empty_explanations"]["f1"]
        counterfactual = xai.get("counterfactual_faithfulness", {})
        row["xai_faithfulness_drop"] = counterfactual.get("mean_probability_drop_after_removal")
        row["xai_selected_statement_fraction"] = counterfactual.get("mean_selected_statement_fraction")
        row["xai_no_positive_drop_rate"] = counterfactual.get("no_positive_drop_rate")
        complete_evidence = counterfactual.get("complete_evidence_only", {})
        row["xai_complete_evidence_faithfulness_drop"] = complete_evidence.get("mean_probability_drop_after_removal")
        row["xai_complete_evidence_no_positive_drop_rate"] = complete_evidence.get("no_positive_drop_rate")
    return row


def run_sweep(
    data_dir: Path,
    output_dir: Path,
    *,
    phase: str,
    models: list[str],
    seeds: list[int],
    epochs: int,
    batch_size: int,
    hidden_dim: int,
    dropout: float,
    learning_rate: float,
    patience: int,
    num_layers: int,
    evidence_loss_weight: float,
    compute_xai: bool,
) -> dict[str, Any]:
    """Run a fair sweep. Validation phase intentionally never evaluates tests."""
    if phase not in {"validation", "final"}:
        raise ValueError("phase must be 'validation' or 'final'")
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluate_tests = phase == "final"
    xai_split = "test_ood" if evaluate_tests else "validation"
    rows: list[dict[str, Any]] = []
    run_reports: list[dict[str, Any]] = []
    for model_name in models:
        for model_seed in seeds:
            run_dir = output_dir / f"{model_name}_seed_{model_seed}"
            report = train(
                data_dir,
                run_dir,
                epochs=epochs,
                hidden_dim=hidden_dim,
                learning_rate=learning_rate,
                model_name=model_name,
                dropout=dropout,
                heads=2,
                num_layers=num_layers,
                batch_size=batch_size,
                model_seed=model_seed,
                patience=patience,
                evidence_loss_weight=evidence_loss_weight,
                evaluate_tests=evaluate_tests,
            )
            xai_metrics = None
            if compute_xai:
                xai_path = run_dir / f"{xai_split}_xai.json"
                xai_payload = explain_split(data_dir, run_dir / "model.pt", xai_path, xai_split, designated_only=True)
                xai_metrics = xai_payload["xai_metrics"]
            rows.append(_metric_row(model_name, model_seed, "validation", report["validation"], xai_metrics if xai_split == "validation" else None))
            if evaluate_tests:
                rows.append(_metric_row(model_name, model_seed, "test_iid", report["test_iid"]["policy_metrics"]))
                rows.append(_metric_row(model_name, model_seed, "test_ood", report["test_ood"]["policy_metrics"], xai_metrics))
            run_reports.append({"model": model_name, "model_seed": model_seed, "report": report, "xai": xai_metrics})
    if evaluate_tests:
        baselines = run_baselines(data_dir, output_dir / "baselines.json")
        for split in ("test_iid", "test_ood"):
            for name, metrics in baselines[split].items():
                if isinstance(metrics, dict) and name != "per_family_recall":
                    rows.append(_metric_row(name, "deterministic", split, metrics))
    summary = _summary(rows)
    _write_csv(output_dir / "runs.csv", rows)
    _write_csv(output_dir / "summary.csv", summary)
    (output_dir / "summary.tex").write_text(_latex(summary), encoding="utf-8")
    payload = {"phase": phase, "models": models, "seeds": seeds, "xai_split": xai_split if compute_xai else None, "runs": run_reports, "summary": summary}
    (output_dir / "campaign.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def summarize_existing_final_runs(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Rebuild final campaign exports from completed run directories.

    This recovery path is deliberately read-only for model checkpoints: it is
    useful if reporting fails after all expensive training jobs have completed.
    """
    rows: list[dict[str, Any]] = []
    run_reports: list[dict[str, Any]] = []
    for report_path in sorted(output_dir.glob("*_seed_*/training_report.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        model_name = report["model"]["name"]
        model_seed = report["model"]["model_seed"]
        xai_path = report_path.parent / "test_ood_xai.json"
        if not xai_path.exists():
            raise FileNotFoundError(f"Missing XAI result for completed run: {xai_path}")
        xai = json.loads(xai_path.read_text(encoding="utf-8"))["xai_metrics"]
        rows.append(_metric_row(model_name, model_seed, "validation", report["validation"]))
        rows.append(_metric_row(model_name, model_seed, "test_iid", report["test_iid"]["policy_metrics"]))
        rows.append(_metric_row(model_name, model_seed, "test_ood", report["test_ood"]["policy_metrics"], xai))
        run_reports.append({"model": model_name, "model_seed": model_seed, "report": report, "xai": xai})
    if not run_reports:
        raise FileNotFoundError(f"No completed final runs under {output_dir}")
    baselines = run_baselines(data_dir, output_dir / "baselines.json")
    for split in ("test_iid", "test_ood"):
        for name, metrics in baselines[split].items():
            if isinstance(metrics, dict) and name != "per_family_recall":
                rows.append(_metric_row(name, "deterministic", split, metrics))
    summary = _summary(rows)
    _write_csv(output_dir / "runs.csv", rows)
    _write_csv(output_dir / "summary.csv", summary)
    (output_dir / "summary.tex").write_text(_latex(summary), encoding="utf-8")
    payload = {"phase": "final", "recovered_without_retraining": True, "runs": run_reports, "summary": summary}
    (output_dir / "campaign.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/sweep"))
    parser.add_argument("--phase", choices=("validation", "final"), default="validation")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=["gat"])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--evidence-loss-weight", type=float, default=0.5)
    parser.add_argument("--no-xai", action="store_true", help="skip supervised statement-level XAI during a validation-only sweep")
    parser.add_argument("--summarize-existing", action="store_true", help="rebuild final CSV/LaTeX from completed runs without retraining")
    args = parser.parse_args()
    payload = summarize_existing_final_runs(args.data, args.out) if args.summarize_existing else run_sweep(args.data, args.out, phase=args.phase, models=args.models, seeds=args.seeds or DEFAULT_SEEDS[args.phase], epochs=args.epochs, batch_size=args.batch_size, hidden_dim=args.hidden_dim, dropout=args.dropout, learning_rate=args.learning_rate, patience=args.patience, num_layers=args.layers, evidence_loss_weight=args.evidence_loss_weight, compute_xai=not args.no_xai)
    print(json.dumps({"phase": payload["phase"], "models": payload.get("models", sorted({run["model"] for run in payload.get("runs", [])})), "seeds": payload.get("seeds", sorted({run["model_seed"] for run in payload.get("runs", [])})), "summary": payload["summary"], "output": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
