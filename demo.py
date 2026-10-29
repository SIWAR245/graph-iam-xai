from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import random
import sys
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")
if os.name == "nt":
    os.system("")
    with contextlib.suppress(AttributeError, ValueError):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data_experiment_3"
DEFAULT_RUN = ROOT / "artifacts" / "experiment_3" / "gcn_L5" / "seed_7"
POLICY = "pol-dev"
FAMILY_TEXT = {
    "wildcard_action": "action wildcard",
    "wildcard_resource": "resource wildcard",
    "missing_condition": "sensitive access without the MFA condition",
    "cross_assume": "cross-role assumption (identity permission + trust policy)",
    "passrole_lambda": "privilege escalation through iam:PassRole + Lambda",
}
LOOKALIKE_TEXT = {
    "trust_only_twin": "role/admin trusts role/dev, but pol-dev has no permission to assume it",
    "invoke_twin": "pol-dev can pass role/admin to a new Lambda function, but can only invoke an existing function",
}


class Style:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def red(self, text: str) -> str:
        return self._wrap("1;31", text)

    def green(self, text: str) -> str:
        return self._wrap("1;32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)


S = Style(sys.stdout.isatty() or "JPY_PARENT_PID" in os.environ)


STEP = False  


def heading(title: str) -> None:
    if STEP:
        input(S.dim("   [Enter] "))
    print()
    print(S.bold(f"── {title} " + "─" * max(0, 70 - len(title))))


def bar(value: float, width: int = 20) -> str:
    filled = round(value * width)
    return "█" * filled + "·" * (width - filled)


def describe(statement: dict[str, Any], max_actions: int = 3) -> str:
    actions = statement.get("actions", [])
    shown = ", ".join(actions[:max_actions]) + (f" (+{len(actions) - max_actions})" if len(actions) > max_actions else "")
    if "principals" in statement:
        target = "principal " + ", ".join(statement["principals"])
    else:
        target = "on " + ", ".join(_short_arn(r) for r in statement.get("resources", []))
    condition = statement.get("condition")
    cond = "no condition" if not condition else "if " + ", ".join(f"{k}={v}" for k, v in sorted(condition.items()))
    return f"{statement['effect']:<5} {shown}  {target}  [{cond}]"


def _short_arn(arn: str) -> str:
    for prefix in ("arn:aws:iam::", "arn:aws:s3:::", "arn:aws:secretsmanager:us-east-1:", "arn:aws:lambda:us-east-1:"):
        if arn.startswith(prefix):
            rest = arn.removeprefix(prefix)
            return rest.split(":", 1)[-1] if prefix != "arn:aws:s3:::" else "s3:" + rest
    return arn


def load(run_dir: Path):
    from explain import _load_model

    return _load_model(run_dir / "model.pt")


def load_account(data_dir: Path, account_id: str) -> dict[str, Any]:
    path = data_dir / "accounts" / f"{account_id}.json"
    if not path.exists():
        raise SystemExit(f"account {account_id} not found in {data_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def split_of(data_dir: Path, account_id: str) -> str:
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    return next((name for name, ids in splits.items() if account_id in ids), "?")


def score(model, account: dict[str, Any]) -> tuple[float, dict[str, float]]:
    from explain import _model_probabilities

    return _model_probabilities(model, account, POLICY)


def oracle(account: dict[str, Any]) -> list[dict[str, Any]]:
    from semantics import findings_for_policy

    return findings_for_policy(account, POLICY)


def statements(account: dict[str, Any], policy_id: str = POLICY) -> list[dict[str, Any]]:
    return next(p for p in account["policies"] if p["id"] == policy_id)["statements"]


def find_statement(account: dict[str, Any], statement_id: str) -> tuple[str, dict[str, Any]] | None:
    for policy in account["policies"]:
        for statement in policy["statements"]:
            if statement["id"] == statement_id:
                return policy["id"], statement
    return None


# ----------------------------------------------------------------------------
# Demo steps
# ----------------------------------------------------------------------------
def show_account(account: dict[str, Any], labels: dict[str, str], split: str, show_policy: bool) -> None:
    heading("Account")
    principals = ", ".join(p["id"] for p in account["principals"] if not p["id"].startswith(("role/workload", "user/automation")))
    print(f"account {account['account_id']}  ({split} split, {account['metadata']['structural_template']} template)")
    print(f"principals: {principals}")
    print(f"policies: {len(account['policies'])}   designated policy {POLICY} (attached to role/dev): {len(labels)} statements")
    if show_policy:
        heading(f"Policy {POLICY}")
        for statement in statements(account):
            print(f"  {labels[statement['id']]}  {describe(statement)}")
    print(S.dim("  statement IDs are hidden: the model sees only actions, resources, conditions and links"))


def show_verdict(model, policy_threshold: float, evidence_threshold: float, account: dict[str, Any], labels: dict[str, str], top: int) -> list[str]:
    probability, evidence = score(model, account)
    alert = probability >= policy_threshold
    heading("Model (GCN, 5 layers, trained on Experiment 3)")
    verdict = S.red("ALERT — risky policy") if alert else S.green("SAFE")
    print(f"risk probability {probability:.3f}   (alert threshold {policy_threshold:.3f}, fixed on validation)   →  {verdict}")
    ranked = sorted(((evidence[sid], sid) for sid in labels), reverse=True)
    selected = [sid for p, sid in ranked if alert and p >= evidence_threshold]
    print(f"\nstatements ranked by the evidence head (selected if ≥ {evidence_threshold:.2f} and the policy is an alert):")
    for p, sid in ranked[:top]:
        mark = S.red(" ◀ selected") if sid in selected else ""
        _, statement = find_statement(account, sid)
        print(f"  {labels[sid]}  {bar(p)} {p:.3f}  {describe(statement)}{mark}")
    if len(ranked) > top:
        print(S.dim(f"  ... {len(ranked) - top} more statements, all below {ranked[top][0]:.3f}"))
    return selected


def show_oracle(account: dict[str, Any], labels: dict[str, str]) -> None:
    findings = oracle(account)
    heading("Semantic oracle (AWS IAM rules, independent of the model)")
    if not findings:
        print(S.green("no reachable risk") + " — the policy is safe under the IAM rules")
        return
    for finding in findings:
        print(S.red(f"RISK: {FAMILY_TEXT.get(finding['family'], finding['family'])}"))
        for line in _witness_lines(account, finding, labels):
            print("   " + line)


def _ref(account: dict[str, Any], statement_ids: list[str], labels: dict[str, str]) -> str:
    parts = []
    for sid in statement_ids:
        if sid in labels:
            parts.append(labels[sid])
        else:
            found = find_statement(account, sid)
            parts.append(f"a statement of {found[0]}" if found else sid)
    return ", ".join(parts)


def _witness_lines(account: dict[str, Any], finding: dict[str, Any], labels: dict[str, str]) -> list[str]:
    family = finding["family"]
    if family == "cross_assume":
        w = finding["assume_witness"]
        trust_ids = w["trust_permission"]["allow_statement_ids"]
        trust = find_statement(account, trust_ids[0])[1] if trust_ids else None
        return [
            f"1. {POLICY} lets role/dev call sts:AssumeRole on {finding['target_role']}   ({_ref(account, w['identity_permission']['allow_statement_ids'], labels)})",
            f"2. the trust policy {w['trust_permission']['trust_policy']} accepts role/dev   ({describe(trust) if trust else '?'})",
            f"3. {finding['target_role']} can {finding['target_action']} on {_short_arn(finding['target_resource'])}",
            S.yellow("   → the risk needs statements from two different policies"),
        ]
    if family == "passrole_lambda":
        w = finding["escalation_witness"]
        return [
            f"1. role/dev can pass {finding['target_role']} to Lambda   ({_ref(account, w['passrole_permission']['allow_statement_ids'], labels)})",
            f"2. role/dev can create a Lambda function   ({_ref(account, w['lambda_create_permission']['allow_statement_ids'], labels)})",
            f"3. role/dev can invoke the new function   ({_ref(account, w['lambda_invoke_permission']['allow_statement_ids'], labels)})",
            f"4. {w['lambda_service_trust']['trust_policy']} lets the Lambda service use {finding['target_role']}",
            f"5. {finding['target_role']} can {finding['target_action']} on {_short_arn(finding['target_resource'])}",
            S.yellow("   → five conditions across three policies must all hold"),
        ]
    return [
        f"{_ref(account, [finding['statement_id']], labels)} gives {finding['principal']} {finding['action']} on {_short_arn(finding['resource'])}",
    ]


def show_removal(model, policy_threshold: float, account: dict[str, Any], labels: dict[str, str], remove: list[str], seed: int) -> None:
    from explain import _remove_statements

    heading("Counterfactual: remove the selected statements")
    base, _ = score(model, account)
    removed = _remove_statements(account, set(remove))
    p_removed, _ = score(model, removed)
    print(f"removed {', '.join(sorted(labels[s] for s in remove))}")
    print(f"  model risk   {base:.3f}  →  {p_removed:.3f}   " + (S.green("alert gone") if p_removed < policy_threshold else S.red("still an alert")))
    print("  oracle       " + (S.green("safe") if not oracle(removed) else S.red("still risky")))
    others = [sid for sid in labels if sid not in remove]
    random_ids = random.Random(seed).sample(others, k=min(len(remove), len(others)))
    p_random, _ = score(model, _remove_statements(account, set(random_ids)))
    heading("Control: remove the same number of random other statements")
    print(f"removed {', '.join(sorted(labels[s] for s in random_ids))}")
    print(f"  model risk   {base:.3f}  →  {p_random:.3f}   " + (S.red("still an alert") if p_random >= policy_threshold else S.yellow("alert gone")))


def complete_twin(account: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
    """Turn a safe look-alike into the corresponding risk with one edit."""
    choices = account["metadata"].get("structure_choices", {})
    changed = copy.deepcopy(account)
    acct = account["account_id"]
    if choices.get("trust_only_twin"):
        statement = next(s for s in statements(changed) if s["id"] == "shadow-assume-admin")
        statement["resources"] = [f"arn:aws:iam::{acct}:role/admin"]
        return changed, "retarget the existing sts:AssumeRole permission of pol-dev to role/admin (which already trusts role/dev)"
    if choices.get("invoke_twin"):
        statement = next(s for s in statements(changed) if s["id"] == "shadow-invoke-lambda")
        statement["resources"] = ["*"]
        return changed, "widen lambda:InvokeFunction from one existing function to any function (*)"
    return None


def show_completion(model, policy_threshold: float, evidence_threshold: float, account: dict[str, Any], labels: dict[str, str], top: int) -> None:
    result = complete_twin(account)
    if result is None:
        print(S.yellow("\nthis account has no completable look-alike (use --pick to find one)"))
        return
    changed, text = result
    heading("Counterfactual: complete the look-alike with one edit")
    print(f"edit: {text}")
    show_verdict(model, policy_threshold, evidence_threshold, changed, labels, top)
    show_oracle(changed, labels)


def pick(data_dir: Path, run_dir: Path) -> None:
    """Suggest accounts from the saved OOD explanations of the selected model."""
    explanations = json.loads((run_dir / "test_ood_xai.json").read_text(encoding="utf-8"))["explanations"]
    heading("Risky accounts (OOD test; detected, exact explanation)")
    seen: set[str] = set()
    for item in explanations:
        families = item["oracle_families"]
        if len(families) != 1 or families[0] in seen:
            continue
        if item["model_alert"] and set(item["explanation_statement_ids"]) == set(item["ground_truth_statement_ids"]):
            seen.add(families[0])
            print(f"  {families[0]:<18} python demo.py --account {item['account_id']} --remove auto")
    heading("Safe look-alikes (OOD test; model and oracle say safe)")
    found: dict[str, str] = {}
    for item in explanations:
        if item["oracle_confirmed"] or item["model_alert"]:
            continue
        choices = load_account(data_dir, item["account_id"])["metadata"].get("structure_choices", {})
        for key in LOOKALIKE_TEXT:
            if choices.get(key) and key not in found and not (key == "invoke_twin" and choices.get("trust_only_twin")):
                found[key] = item["account_id"]
        if len(found) == len(LOOKALIKE_TEXT):
            break
    for key, account_id in found.items():
        print(f"  {LOOKALIKE_TEXT[key]}")
        print(f"      python demo.py --account {account_id} --complete-twin")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--account", help="account ID (see --pick)")
    parser.add_argument("--pick", action="store_true", help="suggest accounts to demonstrate")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help="run directory with model.pt")
    parser.add_argument("--remove", nargs="+", metavar="S", help="'auto' (the selected statements) or labels such as S07")
    parser.add_argument("--complete-twin", action="store_true", help="turn a safe look-alike into the risk it imitates")
    parser.add_argument("--show-policy", action="store_true", help="print every statement of the designated policy")
    parser.add_argument("--top", type=int, default=6, help="ranked statements to show")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random-removal control")
    parser.add_argument("--step", action="store_true", help="pause before each section (press Enter)")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--color", action="store_true", help="force colours (e.g. in a notebook)")
    args = parser.parse_args()
    global STEP
    STEP = args.step
    if args.color:
        S.enabled = True
    if args.no_color:
        S.enabled = False
    if args.pick:
        pick(args.data, args.run)
        return
    if not args.account:
        parser.error("give --account <id> or --pick")

    model, policy_threshold, evidence_threshold = load(args.run)
    account = load_account(args.data, args.account)
    labels = {statement["id"]: f"S{index:02d}" for index, statement in enumerate(statements(account), start=1)}
    show_account(account, labels, split_of(args.data, args.account), args.show_policy)
    selected = show_verdict(model, policy_threshold, evidence_threshold, account, labels, args.top)
    show_oracle(account, labels)
    if args.remove:
        if args.remove == ["auto"]:
            if not selected:
                print(S.yellow("\nno statement selected (no alert) — nothing to remove"))
                return
            to_remove = selected
        else:
            reverse = {label: sid for sid, label in labels.items()}
            unknown = [label for label in args.remove if label not in reverse]
            if unknown:
                parser.error(f"unknown statement labels: {unknown}")
            to_remove = [reverse[label] for label in args.remove]
        show_removal(model, policy_threshold, account, labels, to_remove, args.seed)
    if args.complete_twin:
        show_completion(model, policy_threshold, evidence_threshold, account, labels, args.top)
    print()


if __name__ == "__main__":
    main()
