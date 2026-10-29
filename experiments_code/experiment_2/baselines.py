"""Baselines that make the GNN comparison meaningful and reproducible."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from audit import load_accounts
from semantics import policy_by_id
from semantics import is_broad_action_pattern, is_broad_resource_pattern


def identity_policy_ids(account: dict[str, Any]) -> list[str]:
    return [policy["id"] for policy in account["policies"] if policy["kind"] == "identity"]


def local_rule_prediction(account: dict[str, Any], policy_id: str) -> int:
    """A deliberately local rule baseline; it cannot validate trust or Deny."""
    policy = policy_by_id(account, policy_id)
    for statement in policy["statements"]:
        if statement["effect"] != "Allow":
            continue
        if any(is_broad_action_pattern(action) for action in statement.get("actions", [])) or any(is_broad_resource_pattern(resource) for resource in statement.get("resources", [])):
            return 1
        if statement.get("condition") is None and set(statement.get("resources", [])).intersection(account["sensitive_resources"]):
            return 1
    return 0


def structural_features(account: dict[str, Any], policy_id: str) -> list[float]:
    """Policy-level counts with no oracle output included as a feature."""
    policy = policy_by_id(account, policy_id)
    statements = policy["statements"]
    attached = sum(policy_id in principal.get("attached_policies", []) for principal in account["principals"])
    return [
        float(len(statements)),
        float(sum(statement["effect"] == "Allow" for statement in statements)),
        float(sum(statement["effect"] == "Deny" for statement in statements)),
        float(sum(any(is_broad_action_pattern(action) for action in statement.get("actions", [])) for statement in statements)),
        float(sum(any(is_broad_resource_pattern(resource) for resource in statement.get("resources", [])) for statement in statements)),
        float(sum(statement.get("condition") is None for statement in statements)),
        float(sum(bool(set(statement.get("resources", [])).intersection(account["sensitive_resources"])) for statement in statements)),
        float(sum("sts:AssumeRole" in statement.get("actions", []) for statement in statements)),
        float(sum("iam:PassRole" in statement.get("actions", []) for statement in statements)),
        float(sum("lambda:CreateFunction" in statement.get("actions", []) for statement in statements)),
        float(sum("source_ip" in (statement.get("condition") or {}) for statement in statements)),
        float(sum("principal_org_id" in (statement.get("condition") or {}) for statement in statements)),
        float(sum("passed_to_service" in (statement.get("condition") or {}) for statement in statements)),
        float(sum((statement.get("condition") or {}).get("passed_to_service") == "lambda.amazonaws.com" for statement in statements)),
        float(attached),
    ]


def _records(accounts: list[dict[str, Any]], *, designated_only: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[int] = []
    rules: list[int] = []
    for account in accounts:
        policy_ids = [account["metadata"]["designated_policy"]] if designated_only else identity_policy_ids(account)
        for policy_id in policy_ids:
            features.append(structural_features(account, policy_id))
            labels.append(int(account["labels"]["policy_family"][policy_id] != "none"))
            rules.append(local_rule_prediction(account, policy_id))
    return np.asarray(features), np.asarray(labels), np.asarray(rules)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def run_baselines(data_dir: Path, output_path: Path | None = None) -> dict[str, Any]:
    accounts = load_accounts(data_dir)
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    by_id = {account["account_id"]: account for account in accounts}
    grouped = {name: [by_id[account_id] for account_id in ids] for name, ids in splits.items()}
    x_train, y_train, _ = _records(grouped["train"], designated_only=True)
    classifier = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=7)
    classifier.fit(x_train, y_train)
    result: dict[str, Any] = {
        "training_designated_policies": int(len(y_train)),
        "test_iid": {},
        "test_ood": {},
    }
    for partition in ("test_iid", "test_ood"):
        x_partition, y_partition, local_partition = _records(grouped[partition], designated_only=True)
        result[partition] = {
            "designated_policies": int(len(y_partition)),
            "local_rules": _metrics(y_partition, local_partition),
            "structural_logistic_regression": {
                **_metrics(y_partition, classifier.predict(x_partition)),
                "average_precision": round(float(average_precision_score(y_partition, classifier.predict_proba(x_partition)[:, 1])), 4),
                "roc_auc": round(float(roc_auc_score(y_partition, classifier.predict_proba(x_partition)[:, 1])), 4),
            },
        }
        families = [account["metadata"]["primary_scenario"] for account in grouped[partition]]
        lr_predictions = classifier.predict(x_partition)
        result[partition]["per_family_recall"] = {
            name: {
                family: round(float(np.mean([p for p, f in zip(predictions, families) if f == family])), 4)
                for family in sorted(set(families))
            }
            for name, predictions in (("local_rules", local_partition), ("structural_logistic_regression", lr_predictions))
        }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/baselines.json"))
    args = parser.parse_args()
    print(json.dumps(run_baselines(args.data, args.out), indent=2))


if __name__ == "__main__":
    main()
