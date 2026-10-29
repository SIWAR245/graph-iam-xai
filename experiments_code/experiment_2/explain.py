"""Statement-level XAI with held-out thresholds and counterfactual checks.

The evidence head is trained on recorded mutation-statement labels. Ground
truth is never read during inference: it is used here only after selection to
measure recovery on the requested split.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import torch

from audit import audit_dataset, load_accounts
from graph import build_graph, set_ablation
from model import build_model
from semantics import findings_for_policy


def _load_model(checkpoint_path: Path) -> tuple[torch.nn.Module, float, float]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "evidence_threshold" not in checkpoint:
        raise ValueError(
            "This checkpoint predates the supervised XAI head. Retrain it with the current train.py "
            "before running explain.py."
        )
    model = build_model(
        checkpoint.get("model_name", "sage"),
        checkpoint["metadata"],
        hidden_dim=checkpoint["hidden_dim"],
        dropout=checkpoint.get("dropout", 0.2),
        heads=checkpoint.get("heads", 2),
        num_layers=checkpoint.get("num_layers", 2),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    set_ablation(checkpoint.get("ablation", "none"))
    return model, float(checkpoint["threshold"]), float(checkpoint["evidence_threshold"])


@torch.no_grad()
def _model_probabilities(
    model: torch.nn.Module, account: dict[str, Any], policy_id: str
) -> tuple[float, dict[str, float]]:
    """Predict policy risk and per-statement evidence without oracle inputs."""
    graph = build_graph(account)
    policy_index = graph["policy"].policy_ids.index(policy_id)
    policy_logits, evidence_logits = model.forward_with_evidence(graph.x_dict, graph.edge_index_dict)
    evidence = {
        statement_id: float(probability)
        for statement_id, probability in zip(
            graph["statement"].node_ids, evidence_logits.sigmoid().tolist(), strict=True
        )
    }
    return float(policy_logits[policy_index].softmax(dim=0)[1]), evidence


@torch.no_grad()
def policy_probability(model: torch.nn.Module, account: dict[str, Any], policy_id: str) -> float:
    """Compatibility helper used for counterfactual policy checks."""
    probability, _ = _model_probabilities(model, account, policy_id)
    return probability


def _remove_statements(account: dict[str, Any], statement_ids: set[str]) -> dict[str, Any]:
    """Return a structural counterfactual; original labels are never mutated."""
    counterfactual = copy.deepcopy(account)
    for policy in counterfactual["policies"]:
        policy["statements"] = [statement for statement in policy["statements"] if statement["id"] not in statement_ids]
    return counterfactual


def _policy_statement_ids(account: dict[str, Any], policy_id: str) -> list[str]:
    return [statement["id"] for policy in account["policies"] if policy["id"] == policy_id for statement in policy["statements"]]


def _set_metrics(predicted: set[str], expected: set[str]) -> tuple[int, int, int]:
    return len(predicted & expected), len(predicted - expected), len(expected - predicted)


def _prf(true_positive: int, false_positive: int, false_negative: int) -> dict[str, float]:
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def _scenario_group(record: dict[str, Any]) -> str:
    """Map a record to one interpretable XAI reporting group."""
    families = list(record["oracle_families"])
    if not families:
        return "none"
    return families[0] if len(families) == 1 else "combined"


def _counterfactual_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarise structural checks without hiding zero-drop explanations.

    ``complete_evidence`` contains only records whose selected explanation
    covers every recorded mutation. It avoids treating a partial deletion in
    a combined policy as if it were a pure policy-model faithfulness failure.
    """
    evaluated: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (record, record["counterfactual_validation"])
        for record in records
        if record["counterfactual_validation"] is not None
    ]
    complete_evidence = [
        (record, counterfactual)
        for record, counterfactual in evaluated
        if set(record["ground_truth_statement_ids"]).issubset(set(record["explanation_statement_ids"]))
    ]

    def aggregate(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        if not items:
            return {
                "evaluated_explanations": 0,
                "mean_probability_drop_after_removal": 0.0,
                "mean_probability_with_selected_statements_only": 0.0,
                "mean_selected_statement_fraction": 0.0,
                "no_positive_drop_rate": 0.0,
            }
        counterfactuals = [counterfactual for _, counterfactual in items]
        drops = [float(counterfactual["faithfulness_probability_drop"]) for counterfactual in counterfactuals]
        return {
            "evaluated_explanations": len(counterfactuals),
            "mean_probability_drop_after_removal": round(sum(drops) / len(drops), 4),
            "mean_probability_with_selected_statements_only": round(
                sum(float(counterfactual["probability_with_only_selected"]) for counterfactual in counterfactuals) / len(counterfactuals), 4
            ),
            "mean_selected_statement_fraction": round(
                sum(float(counterfactual["selected_statement_fraction"]) for counterfactual in counterfactuals) / len(counterfactuals), 4
            ),
            "no_positive_drop_rate": round(sum(drop <= 0.0 for drop in drops) / len(drops), 4),
        }

    overall = aggregate(evaluated)
    overall["complete_evidence_only"] = aggregate(complete_evidence)
    return overall


def _risk_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute detection, mask recovery and faithfulness for risk records."""
    detected = [record for record in records if record["model_alert"]]
    conditional = [0, 0, 0]
    end_to_end = [0, 0, 0]
    full_mask_recoveries = 0
    complete_evidence_recoveries = 0
    detected_without_selected_evidence = 0
    for record in records:
        predicted = set(record["explanation_statement_ids"])
        expected = set(record["ground_truth_statement_ids"])
        values = _set_metrics(predicted, expected)
        end_to_end = [current + value for current, value in zip(end_to_end, values)]
        if record["model_alert"]:
            conditional = [current + value for current, value in zip(conditional, values)]
            if not predicted:
                detected_without_selected_evidence += 1
        if predicted == expected:
            full_mask_recoveries += 1
        if expected.issubset(predicted):
            complete_evidence_recoveries += 1

    return {
        "risk_policies": len(records),
        "detected_risk_policies": len(detected),
        "detection_coverage": round(len(detected) / len(records), 4) if records else 0.0,
        "detected_without_selected_evidence": detected_without_selected_evidence,
        "exact_mask_recovery_rate": round(full_mask_recoveries / len(records), 4) if records else 0.0,
        "complete_evidence_recovery_rate": round(complete_evidence_recoveries / len(records), 4) if records else 0.0,
        "conditional_on_detected_risks": _prf(*conditional),
        "end_to_end_with_missed_alerts_as_empty_explanations": _prf(*end_to_end),
        "counterfactual_faithfulness": _counterfactual_metrics(records),
    }


def explain_policy(
    model: torch.nn.Module,
    policy_threshold: float,
    evidence_threshold: float,
    account: dict[str, Any],
    policy_id: str,
    evidence_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Generate one explanation without using mutation cardinality or IDs.

    ``evidence_override`` replaces the evidence-head scores with post-hoc
    attribution scores (see ``posthoc.py``); selection, counterfactual checks
    and metrics are otherwise identical, so the comparison is like-for-like.

    Statements are selected strictly by an evidence threshold selected on the
    validation split. The counterfactual checks whether the selected set is
    necessary (removal lowers risk) and sufficient (retaining it preserves it).
    """
    probability, evidence_probabilities = _model_probabilities(model, account, policy_id)
    if evidence_override is not None:
        evidence_probabilities = {**{key: 0.0 for key in evidence_probabilities}, **evidence_override}
    candidate_statement_ids = _policy_statement_ids(account, policy_id)
    model_alert = probability >= policy_threshold
    evidence_scores = sorted(
        [
            {"statement_id": statement_id, "evidence_probability": round(evidence_probabilities[statement_id], 6)}
            for statement_id in candidate_statement_ids
        ],
        key=lambda item: (-item["evidence_probability"], item["statement_id"]),
    )
    selected = [
        item["statement_id"] for item in evidence_scores
        if model_alert and item["evidence_probability"] >= evidence_threshold
    ]

    counterfactual: dict[str, float | int] | None = None
    if selected:
        selected_set = set(selected)
        probability_without_selected = policy_probability(model, _remove_statements(account, selected_set), policy_id)
        probability_with_only_selected = policy_probability(
            model, _remove_statements(account, set(candidate_statement_ids) - selected_set), policy_id
        )
        counterfactual = {
            "probability_without_selected": round(probability_without_selected, 6),
            "probability_with_only_selected": round(probability_with_only_selected, 6),
            "faithfulness_probability_drop": round(probability - probability_without_selected, 6),
            "selected_statement_count": len(selected),
            "candidate_statement_count": len(candidate_statement_ids),
            "selected_statement_fraction": round(len(selected) / len(candidate_statement_ids), 6),
        }

    findings = findings_for_policy(account, policy_id)
    expected = set(account.get("ground_truth", {}).get("statement_ids", {}).get(policy_id, []))
    semantic_evidence = [{"family": finding["family"], "semantic_witness": finding} for finding in findings]
    return {
        "account_id": account["account_id"],
        "policy_id": policy_id,
        "model_probability": round(probability, 6),
        "policy_threshold": policy_threshold,
        "evidence_threshold": evidence_threshold,
        "model_alert": model_alert,
        "oracle_confirmed": bool(findings),
        "oracle_families": account["labels"]["policy_families"][policy_id],
        "ground_truth_statement_ids": sorted(expected),
        "explanation_statement_ids": selected,
        "evidence_scores": evidence_scores,
        "counterfactual_validation": counterfactual,
        "semantic_evidence": semantic_evidence,
    }


def xai_metrics(explanations: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate overall, per-family and structural XAI quality.

    The aggregate enables model comparison. The disaggregated views are
    essential for interpretation: they expose weak risk families and separate
    single-risk policies from intrinsically multi-causal combined policies.
    """
    risk_records = [record for record in explanations if record["ground_truth_statement_ids"]]
    overall = _risk_metrics(risk_records)
    safe_records = [record for record in explanations if not record["ground_truth_statement_ids"]]
    by_family: dict[str, dict[str, Any]] = {}
    for group in ("wildcard_action", "wildcard_resource", "missing_condition", "cross_assume", "passrole_lambda", "combined"):
        by_family[group] = _risk_metrics([record for record in risk_records if _scenario_group(record) == group])

    safe_alerts = [record for record in safe_records if record["model_alert"]]
    false_alert_explanations = [record for record in safe_alerts if record["explanation_statement_ids"]]
    by_family["none"] = {
        "safe_policies": len(safe_records),
        "alerts": len(safe_alerts),
        "false_alert_rate": round(len(safe_alerts) / len(safe_records), 4) if safe_records else 0.0,
        "alerts_with_nonempty_explanations": len(false_alert_explanations),
    }
    by_composition = {
        "single_family": _risk_metrics([record for record in risk_records if _scenario_group(record) != "combined"]),
        "combined": _risk_metrics([record for record in risk_records if _scenario_group(record) == "combined"]),
    }

    result = {
        "unit": "statement",
        "target": "recorded mutation statements in the classified policy",
        "selection_protocol": "supervised evidence head; threshold fixed on validation only",
        **overall,
        "false_alerts_with_nonempty_explanations": len(false_alert_explanations),
        "by_family": by_family,
        "by_composition": by_composition,
    }
    # Preserved for consumers of the earlier V6 metrics schema.
    result["counterfactual_faithfulness"]["evaluated_risk_explanations"] = result["counterfactual_faithfulness"]["evaluated_explanations"]
    return result


def explain_split(
    data_dir: Path,
    checkpoint_path: Path,
    output_path: Path,
    split: str = "test_ood",
    *,
    designated_only: bool = True,
    skip_audit: bool = False,
) -> dict[str, Any]:
    if not skip_audit:
        audit_dataset(data_dir)
    model, policy_threshold, evidence_threshold = _load_model(checkpoint_path)
    accounts = {account["account_id"]: account for account in load_accounts(data_dir)}
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    explanations: list[dict[str, Any]] = []
    for account_id in splits[split]:
        account = accounts[account_id]
        policy_ids = [account["metadata"]["designated_policy"]] if designated_only else list(account["labels"]["policy_family"])
        explanations.extend(
            explain_policy(model, policy_threshold, evidence_threshold, account, policy_id) for policy_id in policy_ids
        )
    payload = {
        "protocol": "supervised-statement-head-validation-threshold-plus-counterfactual-v2",
        "split": split,
        "designated_only": designated_only,
        "explanations": explanations,
        "xai_metrics": xai_metrics(explanations),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/model.pt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/test_ood_explanations.json"))
    parser.add_argument("--split", choices=("train", "validation", "test_iid", "test_ood"), default="test_ood")
    parser.add_argument("--all-policies", action="store_true", help="explain every identity policy, not only the designated target")
    args = parser.parse_args()
    payload = explain_split(args.data, args.checkpoint, args.out, args.split, designated_only=not args.all_policies)
    print(json.dumps({"explanations": len(payload["explanations"]), "xai_metrics": payload["xai_metrics"], "output": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
