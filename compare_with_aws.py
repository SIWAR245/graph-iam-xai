from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from audit import load_accounts
from semantics import (
    _matching_identity_statements,
    action_matches_resource_service,
    attached_identity_policies,
    new_function_arn,
    principal_by_id,
)

ACTIONS = [
    "s3:GetObject",
    "s3:PutObject",
    "s3:DeleteObject",
    "s3:GetObjectVersion",
    "s3:GetObjectAcl",
    "secretsmanager:GetSecretValue",
    "secretsmanager:DescribeSecret",
    "sts:AssumeRole",
    "iam:PassRole",
    "lambda:CreateFunction",
    "lambda:InvokeFunction",
]

OUTSIDE_IP = "203.0.113.7"
ANSWERS_FILE = "aws_answers.jsonl"


def _contexts(account: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    inside_ip = None
    org_id = None
    for policy in account["policies"]:
        for statement in policy["statements"]:
            condition = statement.get("condition") or {}
            if "source_ip" in condition and inside_ip is None:
                network = condition["source_ip"].split("/")[0]
                parts = network.split(".")
                parts[-1] = "7"
                inside_ip = ".".join(parts)
            if "principal_org_id" in condition and org_id is None:
                org_id = condition["principal_org_id"]
    contexts = [("none", {}), ("mfa", {"mfa": True})]
    if inside_ip:
        contexts.append(("mfa_ip_inside", {"mfa": True, "source_ip": inside_ip}))
    contexts.append(("mfa_ip_outside", {"mfa": True, "source_ip": OUTSIDE_IP}))
    if org_id:
        contexts.append(("mfa_org", {"mfa": True, "principal_org_id": org_id}))
    contexts.append(("mfa_pass_lambda", {"mfa": True, "passed_to_service": "lambda.amazonaws.com"}))
    contexts.append(("mfa_pass_ec2", {"mfa": True, "passed_to_service": "ec2.amazonaws.com"}))
    return contexts


def _aws_context_entries(context: dict[str, Any]) -> list[dict[str, Any]]:
    entries = []
    if "mfa" in context:
        entries.append({"ContextKeyName": "aws:MultiFactorAuthPresent", "ContextKeyType": "boolean",
                        "ContextKeyValues": ["true" if context["mfa"] else "false"]})
    if "source_ip" in context:
        entries.append({"ContextKeyName": "aws:SourceIp", "ContextKeyType": "ip",
                        "ContextKeyValues": [context["source_ip"]]})
    if "principal_org_id" in context:
        entries.append({"ContextKeyName": "aws:PrincipalOrgID", "ContextKeyType": "string",
                        "ContextKeyValues": [context["principal_org_id"]]})
    if "passed_to_service" in context:
        entries.append({"ContextKeyName": "iam:PassedToService", "ContextKeyType": "string",
                        "ContextKeyValues": [context["passed_to_service"]]})
    return entries


def _aws_condition(condition: dict[str, Any] | None) -> dict[str, Any] | None:
    if not condition:
        return None
    out: dict[str, dict[str, Any]] = defaultdict(dict)
    if "mfa" in condition:
        out["Bool"]["aws:MultiFactorAuthPresent"] = "true" if condition["mfa"] else "false"
    if "source_ip" in condition:
        out["IpAddress"]["aws:SourceIp"] = condition["source_ip"]
    if "principal_org_id" in condition:
        out["StringEquals"]["aws:PrincipalOrgID"] = condition["principal_org_id"]
    if "passed_to_service" in condition:
        out["StringEquals"]["iam:PassedToService"] = condition["passed_to_service"]
    return dict(out)


def aws_policy_document(policy: dict[str, Any]) -> str:
    statements = []
    for statement in policy["statements"]:
        aws_statement: dict[str, Any] = {
            "Effect": statement["effect"],
            "Action": statement["actions"],
            "Resource": statement["resources"],
        }
        condition = _aws_condition(statement.get("condition"))
        if condition:
            aws_statement["Condition"] = condition
        statements.append(aws_statement)
    return json.dumps({"Version": "2012-10-17", "Statement": statements}, separators=(",", ":"))


def _concrete(pattern: str) -> str:
    """A concrete ARN matched by the pattern (each wildcard replaced by a name)."""
    return pattern.replace("*", "demo").replace("?", "x")


def _resources(account: dict[str, Any], principal_ids: list[str]) -> list[str]:
    resources: set[str] = set()
    for principal_id in principal_ids:
        for policy in attached_identity_policies(account, principal_id):
            for statement in policy["statements"]:
                for pattern in statement["resources"]:
                    if pattern != "*":
                        resources.add(_concrete(pattern))
    for pattern in account.get("sensitive_resources", []):
        resources.add(_concrete(pattern))
    for principal in account["principals"]:
        if principal["type"] == "role":
            resources.add(f"arn:aws:iam::{account['account_id']}:{principal['id']}")
    resources.add(new_function_arn(account))
    resources.add(f"arn:aws:s3:::{account['account_id']}-unrelated/demo")
    return sorted(resources)


def _target_roles(account: dict[str, Any], principal_id: str) -> list[str]:
    roles = {principal["id"] for principal in account["principals"] if principal["type"] == "role"}
    targets = set()
    for policy in attached_identity_policies(account, principal_id):
        for statement in policy["statements"]:
            if any(a in ("sts:AssumeRole", "iam:PassRole", "*") for a in statement["actions"]):
                for resource in statement["resources"]:
                    name = resource.rsplit(":", 1)[-1]
                    if name in roles:
                        targets.add(name)
    return sorted(targets)


def oracle_decision(account: dict[str, Any], principal_id: str, action: str, resource: str, context: dict[str, Any]) -> str:
    matches = _matching_identity_statements(account, principal_id, action, resource, context)
    if any(statement["effect"] == "Deny" for statement in matches):
        return "explicitDeny"
    if any(statement["effect"] == "Allow" for statement in matches):
        return "allowed"
    return "implicitDeny"


def build_cases(data_dirs: list[Path], per_corpus: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cases = []
    for data_dir in data_dirs:
        accounts = load_accounts(data_dir)
        by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for account in accounts:
            by_scenario[account["metadata"]["primary_scenario"]].append(account)
        scenarios = sorted(by_scenario)
        chosen = []
        for index in range(per_corpus):
            pool = by_scenario[scenarios[index % len(scenarios)]]
            chosen.append(pool.pop(rng.randrange(len(pool))))
        for account in chosen:
            principals = ["role/dev"] + [r for r in _target_roles(account, "role/dev") if r != "role/dev"]
            principals = [p for p in principals if principal_by_id(account, p).get("attached_policies")]
            resources = _resources(account, principals)
            for principal_id in principals:
                documents = [aws_policy_document(p) for p in attached_identity_policies(account, principal_id)
                             if p["kind"] == "identity"]
                for context_name, context in _contexts(account):
                    pairs = [(a, r) for a in ACTIONS for r in resources if action_matches_resource_service(a, r)]
                    cases.append({
                        "corpus": data_dir.name,
                        "account_id": account["account_id"],
                        "scenario": account["metadata"]["primary_scenario"],
                        "principal": principal_id,
                        "context_name": context_name,
                        "context": context,
                        "policy_documents": documents,
                        "actions": sorted({a for a, _ in pairs}),
                        "resources": sorted({r for _, r in pairs}),
                        "oracle": {f"{a}|{r}": oracle_decision(account, principal_id, a, r, context) for a, r in pairs},
                    })
    return cases


def _decisions_from_response(response: dict[str, Any]) -> dict[str, str]:
    """Per action and resource decision.

    With several resources, the simulator returns one result per action whose
    ``EvalResourceName`` is a resource-type template; the decision for each
    requested ARN is in ``ResourceSpecificResults``.
    """
    decisions: dict[str, str] = {}
    for result in response["EvaluationResults"]:
        specific = result.get("ResourceSpecificResults") or []
        if specific:
            for item in specific:
                decisions[f"{result['EvalActionName']}|{item['EvalResourceName']}"] = item["EvalResourceDecision"]
        else:
            decisions[f"{result['EvalActionName']}|{result['EvalResourceName']}"] = result["EvalDecision"]
    return decisions


def ask_aws(cases: list[dict[str, Any]], out_dir: Path, profile: str | None, region: str, workers: int) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import boto3
    from botocore.config import Config

    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    client = session.client("iam", region_name=region,
                            config=Config(retries={"max_attempts": 10, "mode": "adaptive"},
                                          max_pool_connections=max(10, workers)))
    answers_path = out_dir / ANSWERS_FILE
    done = set()
    if answers_path.exists():
        for line in answers_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["case"])
    todo = [index for index in range(len(cases)) if index not in done]
    lock = threading.Lock()
    counter = {"n": len(done)}

    def run(index: int) -> None:
        case = cases[index]
        kwargs: dict[str, Any] = {
            "PolicyInputList": case["policy_documents"],
            "ActionNames": case["actions"],
            "ResourceArns": case["resources"],
            "ContextEntries": _aws_context_entries(case["context"]),
            "MaxItems": 1000,
        }
        decisions: dict[str, str] = {}
        while True:
            response = client.simulate_custom_policy(**kwargs)
            decisions.update(_decisions_from_response(response))
            if not response.get("IsTruncated"):
                break
            kwargs["Marker"] = response["Marker"]
        with lock:
            handle.write(json.dumps({"case": index, "decisions": decisions}) + "\n")
            handle.flush()
            counter["n"] += 1
            if counter["n"] % 50 == 0:
                print(f"{counter['n']}/{len(cases)} simulator calls", flush=True)

    with answers_path.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(run, index) for index in todo]:
            future.result()


def report(cases: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    answers = {}
    answers_path = out_dir / ANSWERS_FILE
    for line in answers_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        answers[row["case"]] = row["decisions"]
    confusion: Counter[tuple[str, str]] = Counter()
    by_action: dict[str, Counter[str]] = defaultdict(Counter)
    by_context: dict[str, Counter[str]] = defaultdict(Counter)
    disagreements = []
    for index, case in enumerate(cases):
        if index not in answers:
            continue
        for key, oracle in case["oracle"].items():
            aws = answers[index].get(key)
            if aws is None:
                continue
            confusion[(oracle, aws)] += 1
            agree = "agree" if oracle == aws else "disagree"
            by_action[key.split("|")[0]][agree] += 1
            by_context[case["context_name"]][agree] += 1
            if oracle != aws:
                disagreements.append({"account_id": case["account_id"], "principal": case["principal"],
                                      "context": case["context"], "request": key, "oracle": oracle, "aws": aws})
    total = sum(confusion.values())
    agreed = sum(n for (o, a), n in confusion.items() if o == a)
    # A coarser comparison: allowed versus not allowed.
    agreed_binary = sum(n for (o, a), n in confusion.items() if (o == "allowed") == (a == "allowed"))
    result = {
        "decisions_compared": total,
        "simulator_calls": len(answers),
        "accounts": len({(c["corpus"], c["account_id"]) for i, c in enumerate(cases) if i in answers}),
        "agreement_three_way": round(agreed / total, 6) if total else None,
        "agreement_allowed_vs_not": round(agreed_binary / total, 6) if total else None,
        "confusion_oracle_vs_aws": {f"{o} -> {a}": n for (o, a), n in sorted(confusion.items())},
        "by_action": {k: dict(v) for k, v in sorted(by_action.items())},
        "by_context": {k: dict(v) for k, v in sorted(by_context.items())},
        "disagreements": disagreements[:200],
        "disagreements_total": len(disagreements),
        "not_covered": "role trust policies (not supported by the AWS simulator)",
    }
    (out_dir / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, nargs="+",
                        default=[Path("data_experiment_3"), Path("data_experiment_3_holdout")])
    parser.add_argument("--accounts", type=int, default=50, help="accounts sampled per corpus")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("artifacts/aws_simulator"))
    parser.add_argument("--profile", default=None, help="AWS CLI profile name")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--workers", type=int, default=4, help="parallel simulator calls")
    parser.add_argument("--dry-run", action="store_true", help="build requests and oracle decisions, no AWS call")
    parser.add_argument("--report-only", action="store_true", help="recompute the report from saved answers")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cases_path = args.out / "cases.json"
    if args.report_only:
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
    else:
        cases = build_cases(args.data, args.accounts, args.seed)
        cases_path.write_text(json.dumps(cases), encoding="utf-8")
    decisions = sum(len(c["oracle"]) for c in cases)
    oracle_counts = Counter(d for c in cases for d in c["oracle"].values())
    print(json.dumps({"simulator_calls": len(cases), "decisions": decisions,
                      "oracle_decisions": dict(oracle_counts)}, indent=2))
    if args.dry_run:
        return
    if not args.report_only:
        ask_aws(cases, args.out, args.profile, args.region, args.workers)
    result = report(cases, args.out)
    print(json.dumps({k: v for k, v in result.items() if k != "disagreements"}, indent=2))


if __name__ == "__main__":
    main()
