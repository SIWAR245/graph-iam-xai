from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.nn import functional as functional
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader

from audit import audit_dataset, load_accounts
from graph import active_ablation, build_graph, set_ablation
from model import MODEL_NAMES, build_model


def _seed_everything(seed: int) -> None:
    """Fix model initialisation and batch ordering, not the frozen dataset."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Deterministic kernels where available (warn instead of failing on ops
    # without a deterministic implementation).
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _split_accounts(data_dir: Path) -> dict[str, list[dict[str, Any]]]:
    accounts = load_accounts(data_dir)
    split_ids = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    by_id = {account["account_id"]: account for account in accounts}
    return {name: [by_id[account_id] for account_id in ids] for name, ids in split_ids.items()}


def _graphs(accounts: list[dict[str, Any]]) -> list[HeteroData]:
    return [build_graph(account) for account in accounts]


def _loader(graphs: list[HeteroData], batch_size: int, *, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(graphs, batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=generator)


def _binary_labels(graphs: list[HeteroData]) -> torch.Tensor:
    labels = [graph["policy"].y[graph["policy"].target_mask] for graph in graphs]
    return (torch.cat(labels) > 0).long()


def _evidence_labels(graphs: list[HeteroData]) -> torch.Tensor:
    """Return mutation labels for statements of the designated policy only."""
    labels = [graph["statement"].evidence_y[graph["statement"].evidence_mask] for graph in graphs]
    return torch.cat(labels)


@torch.no_grad()
def _probabilities(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x_dict, batch.edge_index_dict)
        mask = batch["policy"].target_mask
        probabilities.append(logits[mask].softmax(dim=1)[:, 1].cpu().numpy())
        labels.append((batch["policy"].y[mask] > 0).long().cpu().numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


@torch.no_grad()
def _evidence_probabilities(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Return statement-evidence labels and probabilities for a split."""
    model.eval()
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        _, evidence_logits = model.forward_with_evidence(batch.x_dict, batch.edge_index_dict)
        mask = batch["statement"].evidence_mask
        probabilities.append(evidence_logits[mask].sigmoid().cpu().numpy())
        labels.append(batch["statement"].evidence_y[mask].long().cpu().numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


LOSS_MIN_RELATIVE_DELTA = 0.02


@torch.no_grad()
def _validation_pass(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
    evidence_pos_weight: torch.Tensor,
    evidence_loss_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """One validation pass returning policy/evidence scores and joint loss."""
    model.eval()
    labels, probabilities, evidence_labels, evidence_probabilities = [], [], [], []
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        policy_mask = batch["policy"].target_mask
        batch_labels = (batch["policy"].y[policy_mask] > 0).long()
        statement_mask = batch["statement"].evidence_mask
        logits, evidence_logits = model.forward_with_evidence(batch.x_dict, batch.edge_index_dict)
        loss = functional.cross_entropy(logits[policy_mask], batch_labels, weight=class_weights)
        if evidence_loss_weight > 0:
            loss = loss + evidence_loss_weight * functional.binary_cross_entropy_with_logits(
                evidence_logits[statement_mask], batch["statement"].evidence_y[statement_mask], pos_weight=evidence_pos_weight
            )
        total += float(loss) * int(policy_mask.sum())
        count += int(policy_mask.sum())
        probabilities.append(logits[policy_mask].softmax(dim=1)[:, 1].cpu().numpy())
        labels.append(batch_labels.cpu().numpy())
        evidence_probabilities.append(evidence_logits[statement_mask].sigmoid().cpu().numpy())
        evidence_labels.append(batch["statement"].evidence_y[statement_mask].long().cpu().numpy())
    return (
        np.concatenate(labels), np.concatenate(probabilities),
        np.concatenate(evidence_labels), np.concatenate(evidence_probabilities), total / max(count, 1),
    )


@torch.no_grad()
def _validation_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
    evidence_pos_weight: torch.Tensor,
    evidence_loss_weight: float,
) -> float:
    """Mean joint loss on validation, used to break saturated-AP ties."""
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        policy_mask = batch["policy"].target_mask
        batch_labels = (batch["policy"].y[policy_mask] > 0).long()
        statement_mask = batch["statement"].evidence_mask
        logits, evidence_logits = model.forward_with_evidence(batch.x_dict, batch.edge_index_dict)
        loss = functional.cross_entropy(logits[policy_mask], batch_labels, weight=class_weights)
        if evidence_loss_weight > 0:
            loss = loss + evidence_loss_weight * functional.binary_cross_entropy_with_logits(
                evidence_logits[statement_mask], batch["statement"].evidence_y[statement_mask], pos_weight=evidence_pos_weight
            )
        total += float(loss) * int(policy_mask.sum())
        count += int(policy_mask.sum())
    return total / max(count, 1)


@torch.no_grad()
def _prediction_records(model: nn.Module, accounts: list[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    """Keep account and policy IDs intact for scenario-level reporting."""
    model.eval()
    records: list[dict[str, Any]] = []
    for account in accounts:
        graph = build_graph(account).to(device)
        probabilities = model(graph.x_dict, graph.edge_index_dict).softmax(dim=1)[:, 1].cpu().tolist()
        for index, policy_id in enumerate(graph["policy"].policy_ids):
            label = int(graph["policy"].y[index])
            if label < 0 or not bool(graph["policy"].target_mask[index]):
                continue
            records.append(
                {
                    "account_id": account["account_id"],
                    "policy_id": policy_id,
                    "probability": float(probabilities[index]),
                    "label": int(label > 0),
                    "scenario": account["metadata"]["primary_scenario"],
                    "designated": policy_id == account["metadata"]["designated_policy"],
                }
            )
    return records


def _best_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Select a max-margin F1 threshold from validation scores only.

    Candidate thresholds are the midpoints between consecutive distinct
    validation scores (plus the two extremes).  Among the candidates that
    maximise validation F1 (ties: balanced accuracy), the one with the widest
    gap between its neighbouring scores is kept.

    The previous rule used the observed scores themselves as candidates and
    broke ties by closeness to 0.5.  On a perfectly separable validation set
    every candidate between the highest negative and the lowest positive ties,
    so the rule returned the *lowest validation positive score* (e.g. 0.9997):
    the tightest possible boundary.  Shifted test positives scoring 0.999 were
    then missed even when the ranking was perfect (AP = 1.0).  Taking the
    midpoint of the widest separating gap is the standard max-margin choice
    and still uses validation data only.
    """
    labels = np.asarray(labels).astype(int)
    clipped = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    scores = np.unique(clipped)
    if len(scores) == 1:
        return float(scores[0])
    # Vectorised counts: predicting ``score >= u`` for every distinct u.
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    order = np.searchsorted(scores, clipped)
    pos_at = np.bincount(order[labels == 1], minlength=len(scores))
    neg_at = np.bincount(order[labels == 0], minlength=len(scores))
    tp = np.cumsum(pos_at[::-1])[::-1].astype(float)
    fp = np.cumsum(neg_at[::-1])[::-1].astype(float)
    fn = positives - tp
    tn = negatives - fp
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        tpr = tp / positives if positives else np.zeros_like(tp)
        tnr = tn / negatives if negatives else np.zeros_like(tn)
    balanced = (tpr + tnr) / 2.0
    # Candidate k (k >= 1) is the midpoint between scores[k-1] and scores[k];
    # it predicts exactly the samples with score >= scores[k].  Candidate 0
    # is scores[0] itself (everything positive) with a zero-width gap.
    gaps = np.concatenate([[0.0], scores[1:] - scores[:-1]])
    thresholds = np.concatenate([[scores[0]], (scores[:-1] + scores[1:]) / 2.0])
    keys = np.lexsort((gaps, np.round(balanced, 10), np.round(f1, 10)))
    return float(thresholds[keys[-1]])


def _metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    metrics: dict[str, Any] = {
        "support": int(len(labels)),
        "positive": int(labels.sum()),
        "negative": int(len(labels) - labels.sum()),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "threshold": threshold,
        "confusion_matrix": {"tn": int(matrix[0]), "fp": int(matrix[1]), "fn": int(matrix[2]), "tp": int(matrix[3])},
    }
    if len(set(labels)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(labels, probabilities))
        metrics["average_precision"] = float(average_precision_score(labels, probabilities))
    return {name: round(value, 4) if isinstance(value, float) else value for name, value in metrics.items()}


def _scenario_breakdown(records: list[dict[str, Any]], threshold: float) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for scenario in sorted({record["scenario"] for record in records}):
        selected = [record for record in records if record["scenario"] == scenario and record["designated"]]
        labels = np.asarray([record["label"] for record in selected])
        predictions = np.asarray([record["probability"] >= threshold for record in selected])
        result[scenario] = {
            "support": len(selected), "risk_policies": int(labels.sum()), "alerts": int(predictions.sum()),
            "detected_risks": int(((labels == 1) & predictions).sum()),
            "missed_risks": int(((labels == 1) & ~predictions).sum()),
            "false_alerts": int(((labels == 0) & predictions).sum()),
        }
    return result


def _evaluate_partition(model: nn.Module, accounts: list[dict[str, Any]], device: torch.device, threshold: float) -> dict[str, Any]:
    records = _prediction_records(model, accounts, device)
    labels = np.asarray([record["label"] for record in records])
    probabilities = np.asarray([record["probability"] for record in records])
    return {"policy_metrics": _metrics(labels, probabilities, threshold), "designated_policy_by_scenario": _scenario_breakdown(records, threshold)}


def train(
    data_dir: Path,
    output_dir: Path,
    *,
    epochs: int = 120,
    hidden_dim: int = 64,
    learning_rate: float = 0.003,
    model_name: str = "sage",
    dropout: float = 0.2,
    heads: int = 2,
    num_layers: int = 3,
    batch_size: int = 32,
    model_seed: int = 7,
    patience: int = 25,
    evidence_loss_weight: float = 0.5,
    evaluate_tests: bool = True,
    ablation: str = "none",
    skip_audit: bool = False,
) -> dict[str, Any]:
    """Fit one model seed on a frozen dataset.

    ``evaluate_tests=False`` supports validation-only hyperparameter selection.
    """
    if not skip_audit:
        audit_dataset(data_dir)
    set_ablation(ablation)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    _seed_everything(model_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    accounts = _split_accounts(data_dir)
    graphs = {name: _graphs(group) for name, group in accounts.items()}
    metadata = graphs["train"][0].metadata()
    model = build_model(model_name, metadata, hidden_dim=hidden_dim, dropout=dropout, heads=heads, num_layers=num_layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    labels = _binary_labels(graphs["train"])
    class_counts = torch.bincount(labels, minlength=2).float()
    class_weights = (class_counts.sum() / (2 * class_counts)).to(device)
    evidence_labels = _evidence_labels(graphs["train"])
    evidence_positive = evidence_labels.sum()
    evidence_negative = len(evidence_labels) - evidence_positive
    if evidence_positive <= 0:
        raise ValueError("The training split has no statement-level evidence labels")
    evidence_pos_weight = (evidence_negative / evidence_positive).to(device)
    train_loader = _loader(graphs["train"], batch_size, shuffle=True, seed=model_seed)
    validation_loader = _loader(graphs["validation"], batch_size, shuffle=False, seed=model_seed)

    best_state: dict[str, Any] | None = None
    best_score = -float("inf")
    best_loss = float("inf")
    history: list[dict[str, float]] = []
    best_epoch = 0
    epochs_without_improvement = 0
    epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss, epoch_items = 0.0, 0
        epoch_start = time.perf_counter()
        for batch in train_loader:
            batch = batch.to(device)
            policy_mask = batch["policy"].target_mask
            batch_labels = (batch["policy"].y[policy_mask] > 0).long()
            statement_mask = batch["statement"].evidence_mask
            statement_labels = batch["statement"].evidence_y[statement_mask]
            optimizer.zero_grad()
            logits, evidence_logits = model.forward_with_evidence(batch.x_dict, batch.edge_index_dict)
            policy_loss = functional.cross_entropy(logits[policy_mask], batch_labels, weight=class_weights)
            evidence_loss = functional.binary_cross_entropy_with_logits(
                evidence_logits[statement_mask], statement_labels, pos_weight=evidence_pos_weight
            )
            loss = policy_loss + evidence_loss_weight * evidence_loss
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss) * int(policy_mask.sum())
            epoch_items += int(policy_mask.sum())
        (
            validation_labels, validation_probabilities,
            validation_evidence_labels, validation_evidence_probabilities, validation_loss,
        ) = _validation_pass(model, validation_loader, device, class_weights, evidence_pos_weight, evidence_loss_weight)
        policy_average_precision = average_precision_score(validation_labels, validation_probabilities)
        evidence_average_precision = average_precision_score(validation_evidence_labels, validation_evidence_probabilities)
        # A validation-only composite prevents selecting an excellent policy
        # classifier whose evidence head has already collapsed.  Policy AP
        # deliberately remains the dominant (75%) research objective.
        score = 0.75 * policy_average_precision + 0.25 * evidence_average_precision
        if evidence_loss_weight <= 0:
            score = policy_average_precision
        # The AP composite saturates at 1.0 within a few epochs on this
        # corpus, which previously froze model selection at epoch 2 and let
        # patience stop training at epoch 22 with an under-trained model.
        # A >= 2% relative drop of the validation loss now also counts as an
        # improvement when the (rounded) selection score is unchanged.
        history.append({"epoch": epoch, "train_loss": round(epoch_loss / max(epoch_items, 1), 6), "epoch_seconds": round(time.perf_counter() - epoch_start, 3), "validation_selection_score": round(float(score), 6), "validation_policy_ap": round(float(policy_average_precision), 6), "validation_evidence_ap": round(float(evidence_average_precision), 6), "validation_loss": round(validation_loss, 6)})
        improved = round(float(score), 4) > round(best_score, 4) or (
            round(float(score), 4) == round(best_score, 4) and validation_loss < best_loss * (1 - LOSS_MIN_RELATIVE_DELTA)
        )
        if improved:
            best_score = float(score)
            best_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    validation_labels, validation_probabilities = _probabilities(model, validation_loader, device)
    threshold = _best_threshold(validation_labels, validation_probabilities)
    validation_evidence_labels, validation_evidence_probabilities = _evidence_probabilities(model, validation_loader, device)
    evidence_threshold = _best_threshold(validation_evidence_labels, validation_evidence_probabilities)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(), "metadata": metadata, "model_name": model_name,
            "hidden_dim": hidden_dim, "dropout": dropout, "heads": heads, "num_layers": num_layers, "batch_size": batch_size,
            "threshold": threshold, "evidence_threshold": evidence_threshold,
            "evidence_loss_weight": evidence_loss_weight, "model_seed": model_seed, "ablation": active_ablation(),
            "protocol": "account-disjoint-iid-and-structural-ood-v6-multitask-evidence",
        }, checkpoint,
    )
    report: dict[str, Any] = {
        "dataset": {
            "schema": manifest.get("schema"),
            "data_seed": manifest.get("summary", {}).get("data_seed"),
            "split_seed": manifest.get("summary", {}).get("split_seed"),
            "policy_sentry_version": manifest.get("summary", {}).get("policy_sentry_version"),
        },
        "model": {"name": model_name, "ablation": active_ablation(), "hidden_dim": hidden_dim, "dropout": dropout, "heads": heads, "num_layers": num_layers, "model_seed": model_seed, "batch_size": batch_size},
        "training_objective": {
            "policy_loss": "class-weighted cross entropy",
            "statement_evidence_loss": "positive-weighted binary cross entropy",
            "evidence_loss_weight": evidence_loss_weight,
            "model_selection": "0.75 policy AP + 0.25 statement-evidence AP on validation only (policy AP alone when the evidence weight is 0); ties broken by validation loss",
        },
        "device": str(device), "epochs_requested": epochs, "epochs_completed": epoch,
        "early_stopping_patience": patience, "best_epoch": best_epoch,
        "model_selection_rule": "max validation selection score (rounded to 1e-4); at equal score, a >=2% relative drop of validation loss counts as an improvement",
        "threshold_rule": "max-margin midpoint among validation-F1-optimal thresholds",
        "history": history,
        "training_seconds": round(sum(item.get("epoch_seconds", 0.0) for item in history), 2),
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "best_validation_selection_score": round(best_score, 4),
        "best_validation_average_precision": round(float(average_precision_score(validation_labels, validation_probabilities)), 4),
        "validation": _metrics(validation_labels, validation_probabilities, threshold),
        "validation_statement_evidence": _metrics(
            validation_evidence_labels, validation_evidence_probabilities, evidence_threshold
        ),
        "test_evaluated": evaluate_tests, "checkpoint": str(checkpoint),
    }
    if evaluate_tests:
        report["test_iid"] = _evaluate_partition(model, accounts["test_iid"], device, threshold)
        report["test_ood"] = _evaluate_partition(model, accounts["test_ood"], device, threshold)
    (output_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--model", choices=MODEL_NAMES, default="gat")
    parser.add_argument("--ablation", choices=("none", "no_structural_features", "no_semantic_links", "designated_policy_only"), default="none")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model-seed", type=int, default=7)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--evidence-loss-weight", type=float, default=0.5)
    parser.add_argument("--no-test", action="store_true", help="validation-only hyperparameter selection")
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.out, epochs=args.epochs, hidden_dim=args.hidden_dim, learning_rate=args.learning_rate, model_name=args.model, dropout=args.dropout, heads=args.heads, num_layers=args.layers, batch_size=args.batch_size, model_seed=args.model_seed, patience=args.patience, evidence_loss_weight=args.evidence_loss_weight, evaluate_tests=not args.no_test, ablation=args.ablation), indent=2))


if __name__ == "__main__":
    main()
