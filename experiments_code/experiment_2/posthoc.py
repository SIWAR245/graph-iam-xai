"""Post-hoc explanation baselines for a GAT trained without the evidence head.

This implements the comparison promised in thesis Section 3.10 (baseline 5):
the same attention encoder, trained with ``evidence_loss_weight = 0``, whose
alerts are explained *after the fact*.  Two post-hoc attribution methods are
provided:

* ``saliency``  -- gradient x input on statement nodes (fast; every alert);
* ``gnnexplainer`` -- PyG GNNExplainer with an object-level node mask
  (100 optimisation steps per alert; slow on CPU, so it is run on a
  stratified sample of alerts, see ``--max-per-group``).

For both methods the per-statement scores of the designated policy are
normalised by their maximum, and the selection threshold is chosen on the
validation split only by maximising statement-level F1.  Selection,
counterfactual checks and metrics then reuse ``explain.explain_policy``
unchanged, so the numbers are directly comparable with the supervised
evidence head.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audit import load_accounts
from explain import _load_model, _policy_statement_ids, explain_policy, xai_metrics
from graph import build_graph


class _PolicyLogits(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x_dict: dict[str, torch.Tensor], edge_index_dict: dict[Any, torch.Tensor]) -> torch.Tensor:
        return self.model(x_dict, edge_index_dict)


def _designated_statement_scores(raw: dict[str, float], account: dict[str, Any], policy_id: str) -> dict[str, float]:
    candidates = _policy_statement_ids(account, policy_id)
    values = {statement_id: max(float(raw.get(statement_id, 0.0)), 0.0) for statement_id in candidates}
    top = max(values.values()) if values else 0.0
    return {key: (value / top if top > 0 else 0.0) for key, value in values.items()}


def saliency_scores(model: torch.nn.Module, account: dict[str, Any], policy_id: str) -> dict[str, float]:
    graph = build_graph(account)
    x_dict = {key: value.clone().requires_grad_(True) for key, value in graph.x_dict.items()}
    logits = model(x_dict, graph.edge_index_dict)
    index = graph["policy"].policy_ids.index(policy_id)
    (logits[index, 1] - logits[index, 0]).backward()
    attribution = (x_dict["statement"].grad * x_dict["statement"]).abs().sum(dim=1)
    # Statement features are sparse binary flags; add the gradient norm so a
    # statement with all-zero flags still receives a score.
    attribution = attribution + x_dict["statement"].grad.norm(dim=1)
    raw = dict(zip(graph["statement"].node_ids, attribution.detach().tolist(), strict=True))
    return _designated_statement_scores(raw, account, policy_id)


def gnnexplainer_scores(model: torch.nn.Module, account: dict[str, Any], policy_id: str, epochs: int) -> dict[str, float]:
    from torch_geometric.explain import Explainer, GNNExplainer

    graph = build_graph(account)
    explainer = Explainer(
        _PolicyLogits(model),
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="object",
        edge_mask_type=None,
        model_config={"mode": "multiclass_classification", "task_level": "node", "return_type": "raw"},
    )
    index = graph["policy"].policy_ids.index(policy_id)
    explanation = explainer(graph.x_dict, graph.edge_index_dict, index=index)
    mask = explanation.node_mask_dict["statement"].squeeze(-1).detach().tolist()
    raw = dict(zip(graph["statement"].node_ids, mask, strict=True))
    return _designated_statement_scores(raw, account, policy_id)


def _group(account: dict[str, Any]) -> str:
    families = account["labels"]["policy_families"][account["metadata"]["designated_policy"]]
    return "none" if not families else (families[0] if len(families) == 1 else "combined")


def _sample(accounts: list[dict[str, Any]], max_per_group: int | None, seed: int) -> list[dict[str, Any]]:
    if not max_per_group:
        return accounts
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for account in accounts:
        grouped[_group(account)].append(account)
    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    for group in sorted(grouped):
        members = list(grouped[group])
        rng.shuffle(members)
        chosen.extend(members[:max_per_group])
    return chosen


def _score_split(model, threshold, accounts, method, epochs):
    scored: list[tuple[dict[str, Any], dict[str, float] | None, float]] = []
    for account in accounts:
        policy_id = account["metadata"]["designated_policy"]
        start = time.perf_counter()
        graph = build_graph(account)
        with torch.no_grad():
            probability = float(model(graph.x_dict, graph.edge_index_dict)[graph["policy"].policy_ids.index(policy_id)].softmax(0)[1])
        scores = None
        if probability >= threshold:
            scores = saliency_scores(model, account, policy_id) if method == "saliency" else gnnexplainer_scores(model, account, policy_id, epochs)
        scored.append((account, scores, time.perf_counter() - start))
    return scored


def _select_threshold(scored, grid=np.linspace(0.05, 1.0, 20)) -> float:
    best_threshold, best_f1 = 1.0, -1.0
    for value in grid:
        tp = fp = fn = 0
        for account, scores, _ in scored:
            if scores is None:
                continue
            expected = set(account.get("ground_truth", {}).get("statement_ids", {}).get(account["metadata"]["designated_policy"], []))
            if not expected:
                continue
            selected = {key for key, score in scores.items() if score >= value}
            tp += len(selected & expected)
            fp += len(selected - expected)
            fn += len(expected - selected)
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1 + 1e-12:
            best_threshold, best_f1 = float(value), f1
    return best_threshold


def run(data_dir: Path, run_dir: Path, method: str, *, max_per_group: int | None, epochs: int, seed: int) -> dict[str, Any]:
    model, threshold, _ = _load_model(run_dir / "model.pt")
    accounts = {account["account_id"]: account for account in load_accounts(data_dir)}
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    validation = _sample([accounts[i] for i in splits["validation"]], max_per_group, seed)
    validation_scored = _score_split(model, threshold, validation, method, epochs)
    selection_threshold = _select_threshold(validation_scored)
    results: dict[str, Any] = {"method": method, "selection_threshold": selection_threshold, "validation_accounts": len(validation)}
    for split in ("test_iid", "test_ood"):
        members = _sample([accounts[i] for i in splits[split]], max_per_group, seed)
        scored = _score_split(model, threshold, members, method, epochs)
        explanations = []
        for account, scores, _ in scored:
            policy_id = account["metadata"]["designated_policy"]
            override = scores if scores is not None else {}
            explanations.append(explain_policy(model, threshold, selection_threshold, account, policy_id, evidence_override=override))
        seconds = [elapsed for _, scores, elapsed in scored if scores is not None]
        payload = {
            "protocol": f"posthoc-{method}-validation-threshold",
            "split": split,
            "sampled_max_per_group": max_per_group,
            "selection_threshold": selection_threshold,
            "mean_seconds_per_explained_alert": round(float(np.mean(seconds)), 3) if seconds else None,
            "explanations": explanations,
            "xai_metrics": xai_metrics(explanations),
        }
        (run_dir / f"{split}_posthoc_{method}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        results[split] = {"accounts": len(members), "mean_seconds_per_explained_alert": payload["mean_seconds_per_explained_alert"]}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--method", choices=("saliency", "gnnexplainer"), default="saliency")
    parser.add_argument("--max-per-group", type=int, default=None, help="stratified sample size per family (and for healthy)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for run_dir in args.run_dirs:
        print(json.dumps({"run": str(run_dir), **run(args.data, run_dir, args.method, max_per_group=args.max_per_group, epochs=args.epochs, seed=7)}), flush=True)


if __name__ == "__main__":
    main()
