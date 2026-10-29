from __future__ import annotations

import argparse
import copy
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from generator import label_account
from validation import validate_account

Account = dict[str, Any]


def _statement(account: Account, policy_id: str, statement_id: str) -> dict[str, Any]:
    policy = next(p for p in account["policies"] if p["id"] == policy_id)
    return next(s for s in policy["statements"] if s["id"] == statement_id)


def unchanged(account: Account) -> Account:
    return account


def trust_with_mfa(account: Account) -> Account:
    """cross_assume: put the MFA condition back on the trust statement."""
    _statement(account, "trust-data-steward", "data-steward-trust-dev")["condition"] = {"mfa": True}
    return account


def seen_role(account: Account) -> Account:
    """cross_assume: rename the new target role to the one of the challenge template."""
    return json.loads(json.dumps(account).replace("data-steward", "backup-admin"))


def seen_role_with_mfa(account: Account) -> Account:
    return seen_role(trust_with_mfa(account))


def s3_new_action(account: Account) -> Account:
    """missing_condition: unseen S3 action on the finance data instead of the secret."""
    finance = account["sensitive_resources"][0]
    statement = _statement(account, "pol-dev", "risk-describe-payments-no-mfa")
    statement["actions"], statement["resources"] = ["s3:GetObjectAcl"], [finance]
    for mutation in account["mutations"]:
        if mutation["family"] == "missing_condition":
            mutation["parameters"].update(action="s3:GetObjectAcl", resource=finance)
    return account


VARIANTS: dict[str, tuple[str, Callable[[Account], Account]]] = {
    "cross_assume_original": ("cross_assume", unchanged),
    "cross_assume_mfa_trust": ("cross_assume", trust_with_mfa),
    "cross_assume_seen_role": ("cross_assume", seen_role),
    "cross_assume_seen_role_mfa": ("cross_assume", seen_role_with_mfa),
    "missing_condition_original": ("missing_condition", unchanged),
    "missing_condition_s3_new_action": ("missing_condition", s3_new_action),
}


def build_variant(accounts: list[Account], family: str, transform: Callable[[Account], Account], out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "accounts").mkdir(parents=True)
    ids = []
    for original in accounts:
        if original["metadata"]["primary_scenario"] != family:
            continue
        account = transform(copy.deepcopy(original))
        account.pop("labels", None)
        account.pop("ground_truth", None)
        validate_account(account)
        label_account(account)
        observed = account["labels"]["policy_families"]["pol-dev"]
        if observed != [family]:
            raise ValueError(f"variant of {account['account_id']} is labelled {observed}, expected [{family!r}]")
        (out_dir / "accounts" / f"{account['account_id']}.json").write_text(json.dumps(account), encoding="utf-8")
        ids.append(account["account_id"])
    splits = {"train": [], "validation": [], "test_iid": [], "test_ood": ids}
    (out_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data_experiment_3_holdout"))
    parser.add_argument("--runs", type=Path, default=Path("artifacts/experiment_3"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/experiment_3_holdout/diagnosis"))
    args = parser.parse_args()

    from explain import explain_split

    accounts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((args.data / "accounts").glob("*.json"))]
    checkpoints = sorted(args.runs.glob("gcn_L5/seed_*/model.pt")) + sorted(args.runs.glob("gat_L5/seed_*/model.pt"))
    results: dict[str, dict[str, str]] = {}
    for name, (family, transform) in VARIANTS.items():
        variant_dir = args.out / "data" / name
        build_variant(accounts, family, transform, variant_dir)
        for checkpoint in checkpoints:
            run = str(checkpoint.parent.relative_to(args.runs))
            explanations = explain_split(variant_dir, checkpoint, args.out / name / run / "xai.json", "test_ood", skip_audit=True)["explanations"]
            detected = sum(e["model_alert"] for e in explanations)
            exact = sum(e["model_alert"] and set(e["explanation_statement_ids"]) == set(e["ground_truth_statement_ids"]) for e in explanations)
            results.setdefault(name, {})[run] = f"{detected}/{len(explanations)} detected, {exact} exact"
            print(name, run, results[name][run], flush=True)
    (args.out / "diagnosis.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
