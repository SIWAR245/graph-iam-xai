"""Audit generated accounts against the IAM semantic oracle before training."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from config import RISK_FAMILIES
from generator import SCENARIOS, label_account
from validation import validate_account


def load_accounts(data_dir: Path) -> list[dict[str, Any]]:
    accounts_dir = data_dir / "accounts"
    if not accounts_dir.exists():
        raise FileNotFoundError(f"No accounts directory at {accounts_dir}")
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(accounts_dir.glob("*.json"))]


def audit_dataset(data_dir: Path) -> dict[str, Any]:
    accounts = load_accounts(data_dir)
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    all_split_ids: list[str] = []
    account_ids = {account["account_id"] for account in accounts}
    expected_splits = {"train", "validation", "test_iid", "test_ood"}
    if set(splits) != expected_splits:
        errors.append(f"Expected split names {sorted(expected_splits)}, found {sorted(splits)}")
    split_digest = hashlib.sha256((data_dir / "splits.json").read_bytes()).hexdigest()
    if manifest.get("splits_sha256") != split_digest:
        errors.append("Split file hash differs from manifest")

    for split_name, ids in splits.items():
        duplicates = [account_id for account_id, count in Counter(ids).items() if count > 1]
        if duplicates:
            errors.append(f"{split_name}: duplicate account ids {duplicates}")
        all_split_ids.extend(ids)
    if len(all_split_ids) != len(set(all_split_ids)):
        errors.append("An account appears in more than one split")
    if set(all_split_ids) != account_ids:
        errors.append("Splits do not cover exactly the generated accounts")

    scenario_counts: Counter[str] = Counter()
    mutation_counts: Counter[str] = Counter()
    policy_count = 0
    for account in accounts:
        try:
            validate_account(account)
        except ValueError as error:
            errors.append(f"{account['account_id']}: invalid account schema: {error}")
            continue
        stored = account.get("labels")
        recomputed = json.loads(json.dumps(account))
        recomputed.pop("labels", None)
        label_account(recomputed)
        if stored != recomputed["labels"]:
            errors.append(f"{account['account_id']}: stored labels or witnesses differ from oracle")
        if account.get("ground_truth") != recomputed.get("ground_truth"):
            errors.append(f"{account['account_id']}: stored XAI ground truth differs from mutation records")
        account_path = data_dir / "accounts" / f"{account['account_id']}.json"
        digest = hashlib.sha256(account_path.read_bytes()).hexdigest()
        if manifest.get("account_sha256", {}).get(account["account_id"]) != digest:
            errors.append(f"{account['account_id']}: account hash differs from manifest")
        scenario = account["metadata"]["primary_scenario"]
        scenario_counts[scenario] += 1
        designated = account["metadata"]["designated_policy"]
        observed = set(stored["policy_families"].get(designated, [])) if stored else set()
        expected = set(RISK_FAMILIES) if scenario == "combined" else ({scenario} if scenario != "none" else set())
        if observed != expected:
            errors.append(f"{account['account_id']}: expected {sorted(expected)}, oracle gave {sorted(observed)}")
        findings = stored["witnesses"].get(designated, []) if stored else []
        for mutation in account.get("mutations", []):
            mutation_counts[mutation["operator"]] += 1
            family = mutation.get("family")
            if mutation["kind"] == "risk" and family not in RISK_FAMILIES:
                errors.append(f"{account['account_id']}: mutation names an unknown risk family {family!r}")
                continue
            linked = [
                finding
                for finding in findings
                if set(mutation["statement_ids"])
                & ({finding.get("statement_id", "")} | set(finding.get("statement_ids", [])))
            ]
            if mutation["expected_finding"]:
                if not any(finding["family"] == family for finding in linked):
                    errors.append(f"{account['account_id']}: mutation {mutation['operator']} lacks its expected oracle witness")
            elif linked:
                errors.append(f"{account['account_id']}: safe mutation {mutation['operator']} unexpectedly contributes to a finding")
        policy_count += len(stored["policy_family"]) if stored else 0

    membership = {account_id: split_name for split_name, ids in splits.items() for account_id in ids}
    for account in accounts:
        split_name = membership.get(account["account_id"])
        template = account["metadata"]["structural_template"]
        expected_template = "challenge" if split_name == "test_ood" else "standard"
        if split_name and template != expected_template:
            errors.append(f"{account['account_id']}: {template} account is incorrectly placed in {split_name}")

    for scenario in SCENARIOS:
        for split_name, ids in splits.items():
            members = [account for account in accounts if account["account_id"] in ids]
            if not any(account["metadata"]["primary_scenario"] == scenario for account in members):
                errors.append(f"{split_name}: scenario {scenario} is absent")

    report = {
        "ok": not errors,
        "accounts": len(accounts),
        "identity_policies": policy_count,
        "scenario_counts": dict(scenario_counts),
        "mutation_counts": dict(mutation_counts),
        "split_counts": {name: len(ids) for name, ids in splits.items()},
        "errors": errors,
    }
    if errors:
        raise AssertionError(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(json.dumps(audit_dataset(args.data), indent=2))


if __name__ == "__main__":
    main()
