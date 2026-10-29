from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from config import RISK_FAMILIES
from mutations import record_mutation
from policy_sentry_adapter import POLICY_SENTRY_VERSION, least_privilege_statements
from semantics import (
    LAMBDA_SERVICE_PRINCIPAL,
    findings_for_policy,
    policy_family,
    role_arn,
)
from validation import validate_account

REGION = "us-east-1"
SCENARIOS = ("none", *RISK_FAMILIES, "combined")
HEALTHY_PROFILES = ("s3_read", "s3_write", "secret_read", "dynamodb_read", "lambda_read", "mixed")
# A balanced binary task: 50% healthy accounts, 50% risky accounts.  The five
# individual mutation families remain represented, and combined mutations are
# deliberately oversampled because they are the most realistic multi-hop case.
SCENARIO_WEIGHTS = {
    "none": 1 / 2,
    "wildcard_action": 1 / 14,
    "wildcard_resource": 1 / 14,
    "missing_condition": 1 / 14,
    "cross_assume": 1 / 14,
    "passrole_lambda": 1 / 14,
    "combined": 1 / 7,
}


def _s3_objects(account_id: str, name: str) -> str:
    return f"arn:aws:s3:::{account_id}-{name}/*"


def _secret(account_id: str, name: str) -> str:
    return f"arn:aws:secretsmanager:{REGION}:{account_id}:secret:{name}-*"


def _dynamodb_table(account_id: str, name: str) -> str:
    return f"arn:aws:dynamodb:{REGION}:{account_id}:table/{name}"


def _lambda_function(account_id: str, name: str) -> str:
    return f"arn:aws:lambda:{REGION}:{account_id}:function:{name}"


def _statement(
    statement_id: str,
    effect: str,
    actions: list[str],
    resources: list[str] | None = None,
    *,
    principals: list[str] | None = None,
    condition: dict[str, Any] | None = None,
) -> dict[str, Any]:
    statement: dict[str, Any] = {"id": statement_id, "effect": effect, "actions": actions, "condition": condition}
    if resources is not None:
        statement["resources"] = resources
    if principals is not None:
        statement["principals"] = principals
    return statement


def _healthy_statements(account_id: str, profile: str, policy_id: str, namespace: str = "") -> list[dict[str, Any]]:
    """Generate a clean Policy Sentry policy with a distinct resource shape."""
    suffix = f"-{namespace}" if namespace else ""
    application = _s3_objects(account_id, f"application{suffix}")
    reports = _s3_objects(account_id, f"reports{suffix}")
    operations_secret = _secret(account_id, f"operations{suffix}")
    telemetry = _dynamodb_table(account_id, f"telemetry{suffix}")
    reporting_function = _lambda_function(account_id, f"reporting{suffix}")
    if profile == "s3_read":
        return least_privilege_statements(policy_id, read=[application])
    if profile == "s3_write":
        return least_privilege_statements(policy_id, write=[application])
    if profile == "secret_read":
        return least_privilege_statements(policy_id, read=[operations_secret])
    if profile == "dynamodb_read":
        return least_privilege_statements(policy_id, read=[telemetry])
    if profile == "lambda_read":
        return least_privilege_statements(policy_id, read=[reporting_function])
    if profile == "mixed":
        return least_privilege_statements(policy_id, read=[reports], write=[application])
    raise ValueError(f"Unknown healthy profile {profile!r}")


def _healthy_dev_statements(account_id: str, profile: str) -> list[dict[str, Any]]:
    return _healthy_statements(account_id, profile, "pol-dev")


def _sensitive_reads(choice: str, finance: str, payments: str) -> list[str]:
    return {"finance": [finance], "payments": [payments], "both": [finance, payments]}[choice]


def _base_account(account_id: str, healthy_profile: str, choices: dict[str, Any] | None = None) -> dict[str, Any]:
    finance = _s3_objects(account_id, "finance")
    payments = _secret(account_id, "payments")
    reports = _s3_objects(account_id, "reports")
    admin_role = "role/admin"
    return {
        "account_id": account_id,
        "sensitive_resources": [finance, payments],
        "principals": [
            {"id": "user/alice", "type": "user", "attached_policies": ["pol-alice"]},
            {"id": "role/dev", "type": "role", "attached_policies": ["pol-dev"]},
            {"id": "role/analyst", "type": "role", "attached_policies": ["pol-analyst"]},
            {"id": admin_role, "type": "role", "attached_policies": ["pol-admin"], "trust_policy": "trust-admin"},
            # Benign-twin roles present in every account (Experiment 2).  ``role/auditor``
            # has sensitive access and trusts ``role/dev``, but ``pol-dev``
            # explicitly denies assuming it and Lambda cannot assume it.
            # ``role/lambda-worker`` is assumable by Lambda but holds no
            # sensitive permission.
            {"id": "role/auditor", "type": "role", "attached_policies": ["pol-auditor"], "trust_policy": "trust-auditor"},
            {"id": "role/lambda-worker", "type": "role", "attached_policies": ["pol-lambda-worker"], "trust_policy": "trust-lambda-worker"},
            {"id": LAMBDA_SERVICE_PRINCIPAL, "type": "service"},
        ],
        "policies": [
            {"id": "pol-alice", "kind": "identity", "statements": least_privilege_statements("pol-alice", read=[reports])},
            {"id": "pol-dev", "kind": "identity", "statements": _healthy_dev_statements(account_id, healthy_profile)},
            {"id": "pol-analyst", "kind": "identity", "statements": least_privilege_statements("pol-analyst", read=[reports])},
            # Experiment 3: the sensitive permissions of the target role vary, so the
            # model must check "holds sensitive access", not one fingerprint.
            {"id": "pol-admin", "kind": "identity", "statements": least_privilege_statements("pol-admin", read=_sensitive_reads((choices or {}).get("admin_reads", "both"), finance, payments))},
            {
                "id": "trust-admin",
                "kind": "trust",
                "owner": admin_role,
                "statements": [
                    _statement("admin-trust-analyst", "Allow", ["sts:AssumeRole"], principals=["role/analyst"], condition={"mfa": True}),
                    _statement("admin-trust-lambda", "Allow", ["sts:AssumeRole"], principals=[LAMBDA_SERVICE_PRINCIPAL]),
                ],
            },
            {"id": "pol-auditor", "kind": "identity", "statements": least_privilege_statements("pol-auditor", read=_sensitive_reads((choices or {}).get("auditor_reads", "finance"), finance, payments))},
            {
                "id": "trust-auditor",
                "kind": "trust",
                "owner": "role/auditor",
                "statements": [_statement("auditor-trust-dev", "Allow", ["sts:AssumeRole"], principals=["role/dev"], condition={"mfa": True})],
            },
            {"id": "pol-lambda-worker", "kind": "identity", "statements": least_privilege_statements("pol-lambda-worker", read=[_s3_objects(account_id, "lambda-artifacts")])},
            {
                "id": "trust-lambda-worker",
                "kind": "trust",
                "owner": "role/lambda-worker",
                "statements": [_statement("lambda-worker-trust-lambda", "Allow", ["sts:AssumeRole"], principals=[LAMBDA_SERVICE_PRINCIPAL])],
            },
        ],
        "mutations": [],
    }


def _policy(account: dict[str, Any], policy_id: str) -> dict[str, Any]:
    return next(policy for policy in account["policies"] if policy["id"] == policy_id)


def _append_noise(account: dict[str, Any], tag: str) -> None:
    """Policy Sentry-generated legitimate context which carries no risk label."""
    logs = _s3_objects(account["account_id"], "logs")
    _policy(account, "pol-dev")["statements"].extend(least_privilege_statements(f"pol-dev-noise-{tag}", read=[logs]))


def _append_benign_topology(account: dict[str, Any], rng: random.Random, template: str) -> None:
    """Add variable, Policy-Sentry-generated non-risk context.

    The same range of additional principals and policies is sampled for IID and
    OOD accounts. The OOD template changes resource names and trust topology,
    rather than policy size alone, so node count cannot serve as a label proxy.
    """
    account_id = account["account_id"]
    count = rng.randint(2, 5)
    profiles = list(HEALTHY_PROFILES)
    role_count = 0
    trust_count = 0
    for index in range(count):
        is_role = rng.random() < 0.65
        principal_id = f"role/workload-{index}" if is_role else f"user/automation-{index}"
        policy_id = f"pol-context-{index}"
        profile = rng.choice(profiles)
        account["principals"].append({"id": principal_id, "type": "role" if is_role else "user", "attached_policies": [policy_id]})
        account["policies"].append(
            {
                "id": policy_id,
                "kind": "identity",
                "statements": _healthy_statements(account_id, profile, policy_id, namespace=f"ctx-{index}"),
            }
        )
        if is_role:
            role_count += 1
            # Only an analyst is named in trust. It has no matching assume-role
            # identity permission, so this remains a safe structural variation.
            if rng.random() < {"challenge": 0.60, HOLDOUT_TEMPLATE: 0.30}.get(template, 0.45):
                trust_id = f"trust-workload-{index}"
                account["principals"][-1]["trust_policy"] = trust_id
                account["policies"].append(
                    {
                        "id": trust_id,
                        "kind": "trust",
                        "owner": principal_id,
                        "statements": [
                            _statement(
                                f"workload-{index}-trust-analyst",
                                "Allow",
                                ["sts:AssumeRole"],
                                principals=["role/analyst"],
                                condition={"mfa": True, "principal_org_id": "o-demo"},
                            )
                        ],
                    }
                )
                trust_count += 1
    account["metadata_topology"] = {
        "extra_principals": count,
        "extra_roles": role_count,
        "extra_trust_policies": trust_count,
        "profiles": profiles,
    }


def _add_challenge_target_role(account: dict[str, Any], template: str = "challenge") -> str:
    """Add a target role and service unseen in standard accounts."""
    if template == "holdout":
        return _add_holdout_target_role(account)
    target_role = "role/backup-admin"
    if any(principal["id"] == target_role for principal in account["principals"]):
        return target_role
    payments = account["sensitive_resources"][1]
    account["principals"].append(
        {"id": target_role, "type": "role", "attached_policies": ["pol-backup-admin"], "trust_policy": "trust-backup-admin"}
    )
    account["policies"].extend(
        [
            {"id": "pol-backup-admin", "kind": "identity", "statements": least_privilege_statements("pol-backup-admin", read=[payments])},
            {
                "id": "trust-backup-admin",
                "kind": "trust",
                "owner": target_role,
                "statements": [
                    _statement("backup-admin-trust-analyst", "Allow", ["sts:AssumeRole"], principals=["role/analyst"], condition={"mfa": True}),
                    _statement("backup-admin-trust-lambda", "Allow", ["sts:AssumeRole"], principals=[LAMBDA_SERVICE_PRINCIPAL]),
                ],
            },
        ]
    )
    return target_role


def _add_holdout_target_role(account: dict[str, Any]) -> str:
    """Held-out target role (never used to design or select anything)."""
    target_role = "role/data-steward"
    if any(principal["id"] == target_role for principal in account["principals"]):
        return target_role
    finance = account["sensitive_resources"][0]
    account["principals"].append(
        {"id": target_role, "type": "role", "attached_policies": ["pol-data-steward"], "trust_policy": "trust-data-steward"}
    )
    account["policies"].extend(
        [
            {"id": "pol-data-steward", "kind": "identity", "statements": least_privilege_statements("pol-data-steward", read=[finance])},
            {
                "id": "trust-data-steward",
                "kind": "trust",
                "owner": target_role,
                "statements": [
                    _statement("data-steward-trust-analyst", "Allow", ["sts:AssumeRole"], principals=["role/analyst"], condition={"mfa": True}),
                    _statement("data-steward-trust-lambda", "Allow", ["sts:AssumeRole"], principals=[LAMBDA_SERVICE_PRINCIPAL]),
                ],
            },
        ]
    )
    return target_role


HOLDOUT_TEMPLATE = "holdout"


def _replace_statement(account: dict[str, Any], policy_id: str, statement_id: str, replacement: dict[str, Any]) -> None:
    """Replace one scaffold statement while preserving policy cardinality."""
    statements = _policy(account, policy_id)["statements"]
    for index, statement in enumerate(statements):
        if statement["id"] == statement_id:
            statements[index] = replacement
            return
    raise KeyError(f"No statement {statement_id!r} in policy {policy_id!r}")


WILDCARD_ACTION_POOL = ("*", "s3:Get*", "s3:*Object")
WILDCARD_RESOURCE_POOL = ("*", "arn:aws:s3:::*")
MISSING_CONDITION_ACTION_POOL = ("s3:GetObject", "s3:DeleteObject", "s3:GetObjectVersion")
SHADOW_TARGETS = ("role/admin", "role/lambda-worker")


def _structure_choices(index: int, scenario: str, template: str) -> dict[str, Any]:
    """Per-account random structure that is independent of the risk label (Experiment 3).

    * ``wildcard_action`` / ``wildcard_resource`` / ``missing_condition``
      patterns are drawn from small pools in the standard template, so the
      model cannot memorise one action string; the challenge template keeps
      its own unseen forms (``s3:*``, account-prefixed bucket wildcard,
      ``s3:PutObject``) for OOD testing.
    * The unconditioned ``sts:AssumeRole`` and the EC2-scoped ``iam:PassRole``
      shadow statements target ``role/admin`` or ``role/lambda-worker`` at
      random, so the in-policy degree of a role says nothing about the label.
      For ``cross_assume`` the identity half must target ``role/admin``.
    * ``trust_only_twin``: in some healthy accounts ``role/admin`` trusts
      ``role/dev`` while ``pol-dev`` has no Allow towards it, so the identity
      half of ``cross_assume`` is no longer constant.
    * ``invoke_twin``: in some healthy accounts the Lambda-scoped PassRole goes
      to ``role/admin`` (sensitive, Lambda-trusted) but ``lambda:InvokeFunction``
      is scoped to an existing function, so the new function cannot be run.
    """
    rng = random.Random(f"v9/{index}/{scenario}/{template}")  # seed string kept: changing it changes the data
    standard = template == "standard"
    conjunctive = scenario in {"cross_assume", "combined"}
    passrole = scenario in {"passrole_lambda", "combined"}
    assume_target = "role/admin" if conjunctive else rng.choice(SHADOW_TARGETS)
    return {
        "wildcard_action": rng.choice(WILDCARD_ACTION_POOL) if standard else ("s3:Ge*" if template == HOLDOUT_TEMPLATE else "s3:*"),
        "wildcard_resource": rng.choice(WILDCARD_RESOURCE_POOL) if standard else None,
        "missing_condition_action": rng.choice(MISSING_CONDITION_ACTION_POOL) if standard else ("secretsmanager:DescribeSecret" if template == HOLDOUT_TEMPLATE else "s3:PutObject"),
        "assume_target": assume_target,
        "passrole_shadow_target": rng.choice(SHADOW_TARGETS),
        "network_assume_target": rng.choice(SHADOW_TARGETS),
        "network_pass_target": rng.choice(SHADOW_TARGETS),
        "trust_only_twin": (not conjunctive) and assume_target != "role/admin" and rng.random() < 0.5,
        "invoke_twin": (not passrole) and rng.random() < 0.5,
        "admin_reads": rng.choice(("finance", "payments", "both")),
        "auditor_reads": rng.choice(("finance", "payments", "both")),
    }


def _append_risk(account: dict[str, Any], scenario: str, template: str, choices: dict[str, Any] | None = None) -> None:
    """Replace matched safe scaffolds with semantically reachable risks."""
    choices = choices or _structure_choices(0, scenario, template)
    account_id = account["account_id"]
    application = _s3_objects(account_id, "application")
    finance, _ = account["sensitive_resources"]

    if scenario in {"wildcard_action", "combined"}:
        statement_id = "risk-any-s3-action" if template in {"challenge", HOLDOUT_TEMPLATE} else "risk-any-action"
        action_pattern = choices["wildcard_action"]
        _replace_statement(
            account,
            "pol-dev",
            "shadow-wildcard-action",
            _statement(statement_id, "Allow", [action_pattern], [application], condition={"mfa": True}),
        )
        record_mutation(
            account,
            operator="wildcard_action",
            kind="risk",
            family="wildcard_action",
            parameters={"action_pattern": action_pattern, "resource": application, "required_context": {"mfa": True}},
            statement_ids=[statement_id],
            expected_finding=True,
        )
    if scenario in {"wildcard_resource", "combined"}:
        wildcard_resource = f"arn:aws:s3:::{account_id}-*" if template == "challenge" else choices["wildcard_resource"]
        statement_id = "risk-read-broad-s3" if template == "challenge" else "risk-read-any-resource"
        broad_action = "s3:GetObject"
        if template == HOLDOUT_TEMPLATE:
            wildcard_resource, statement_id, broad_action = "arn:aws:s3:::*-finance/*", "risk-read-finance-anywhere", "s3:GetObjectVersion"
        _replace_statement(
            account,
            "pol-dev",
            "shadow-wildcard-resource",
            _statement(statement_id, "Allow", [broad_action], [wildcard_resource], condition={"mfa": True}),
        )
        record_mutation(
            account,
            operator="wildcard_resource",
            kind="risk",
            family="wildcard_resource",
            parameters={"action": broad_action, "resource_pattern": wildcard_resource, "required_context": {"mfa": True}},
            statement_ids=[statement_id],
            expected_finding=True,
        )
    if scenario in {"missing_condition", "combined"}:
        action, resource = choices["missing_condition_action"], finance
        statement_id = "risk-finance-write-no-mfa" if template == "challenge" else "risk-finance-no-mfa"
        if template == HOLDOUT_TEMPLATE:
            resource, statement_id = account["sensitive_resources"][1], "risk-describe-payments-no-mfa"
        _replace_statement(account, "pol-dev", "shadow-missing-condition", _statement(statement_id, "Allow", [action], [resource]))
        record_mutation(
            account,
            operator="missing_condition",
            kind="risk",
            family="missing_condition",
            parameters={"action": action, "resource": resource, "removed_control": "mfa"},
            statement_ids=[statement_id],
            expected_finding=True,
        )
    if scenario in {"cross_assume", "combined"}:
        target_role = _add_challenge_target_role(account, template) if template != "standard" else "role/admin"
        statement_id = "shadow-assume-admin"
        if target_role == "role/data-steward":
            # Held out: the trust statement carries no MFA condition.
            _replace_statement(
                account, "trust-data-steward", "data-steward-trust-analyst",
                _statement("data-steward-trust-dev", "Allow", ["sts:AssumeRole"], principals=["role/dev"]),
            )
            _replace_statement(
                account, "pol-dev", "shadow-assume-admin",
                _statement(statement_id, "Allow", ["sts:AssumeRole"], [role_arn(target_role, account_id)]),
            )
            statement_ids = [statement_id, "data-steward-trust-dev"]
        elif target_role == "role/admin":
            _replace_statement(
                account, "trust-admin", "admin-trust-analyst",
                _statement("admin-trust-dev", "Allow", ["sts:AssumeRole"], principals=["role/dev"], condition={"mfa": True}),
            )
            statement_ids = [statement_id, "admin-trust-dev"]
        else:
            _replace_statement(
                account, "trust-backup-admin", "backup-admin-trust-analyst",
                _statement("backup-admin-trust-dev", "Allow", ["sts:AssumeRole"], principals=["role/dev"], condition={"mfa": True}),
            )
            _replace_statement(
                account,
                "pol-dev",
                "shadow-assume-admin",
                _statement(statement_id, "Allow", ["sts:AssumeRole"], [role_arn(target_role, account_id)]),
            )
            statement_ids = [statement_id, "backup-admin-trust-dev"]
        record_mutation(
            account,
            operator="cross_assume",
            kind="risk",
            family="cross_assume",
            parameters={"source": "role/dev", "target": target_role, "required_context": {"mfa": True}},
            statement_ids=statement_ids,
            expected_finding=True,
        )
    if scenario in {"passrole_lambda", "combined"}:
        target_role = _add_challenge_target_role(account, template) if template != "standard" else "role/admin"
        passrole_id = "risk-pass-backup-role" if target_role != "role/admin" else "risk-pass-admin-role"
        lambda_id = "risk-create-backup-lambda" if template == "challenge" else "risk-create-lambda"
        if template == HOLDOUT_TEMPLATE:
            passrole_id, lambda_id = "risk-pass-steward-role", "risk-create-steward-lambda"
        # Experiment 2: the risky PassRole replaces the Lambda-scoped *benign twin*
        # (towards the non-sensitive ``role/lambda-worker``), so healthy and
        # risky policies contain the same number of Lambda-scoped PassRole
        # statements; only the passed role (sensitive, Lambda-trusted) differs.
        _replace_statement(
            account,
            "pol-dev",
            "safe-pass-worker-lambda",
            _statement(
                passrole_id,
                "Allow",
                ["iam:PassRole"],
                [role_arn(target_role, account_id)],
                condition={"mfa": True, "passed_to_service": "lambda.amazonaws.com"},
            ),
        )
        _replace_statement(account, "pol-dev", "shadow-create-lambda", _statement(lambda_id, "Allow", ["lambda:CreateFunction"], ["*"], condition={"mfa": True}))
        record_mutation(
            account,
            operator="passrole_lambda",
            kind="risk",
            family="passrole_lambda",
            parameters={"source": "role/dev", "target": target_role, "service": "lambda.amazonaws.com"},
            statement_ids=[passrole_id, lambda_id, "shadow-invoke-lambda"],
            expected_finding=True,
        )
    if template in {"challenge", HOLDOUT_TEMPLATE}:
        _append_noise(account, scenario)


def _append_hard_safe_patterns(account: dict[str, Any], scenario: str, variant: int, template: str, choices: dict[str, Any] | None = None) -> None:
    """Add the same unrelated hard-negative controls to every primary policy.

    These controls are deliberately disjoint from the injected risk target.
    Otherwise the class ``none`` would have more statements than every risk
    class, creating an invalid size-based shortcut for a tabular baseline.
    """
    account_id = account["account_id"]
    guardrails = _s3_objects(account_id, "guardrails")
    finance, payments = account["sensitive_resources"]
    dev = _policy(account, "pol-dev")["statements"]
    is_challenge = template in {"challenge", HOLDOUT_TEMPLATE}
    choices = choices or _structure_choices(variant, scenario, template)
    action_pattern = choices["wildcard_action"]
    broad_resource = f"arn:aws:s3:::{account_id}-guardrails-*"
    network = ("10.30.0.0/16" if template == HOLDOUT_TEMPLATE else "10.20.0.0/16") if is_challenge else "10.10.0.0/16"
    action_id = "shadow-wildcard-action"
    action_deny_id = "safe-background-deny-s3" if is_challenge else "safe-background-deny-any"
    resource_id = "shadow-wildcard-resource"

    dev.extend(
        [
            _statement(action_id, "Allow", [action_pattern], [guardrails], condition={"mfa": True}),
            _statement(action_deny_id, "Deny", [action_pattern], [guardrails], condition={"mfa": True}),
            _statement(resource_id, "Allow", ["s3:GetObject"], [broad_resource], condition={"mfa": True}),
            _statement("safe-background-deny-resource", "Deny", ["s3:GetObject"], [broad_resource], condition={"mfa": True}),
            _statement("safe-background-sensitive-mfa", "Allow", ["s3:GetObject"], [finance], condition={"mfa": True, "source_ip": network}),
            _statement("safe-background-secret-org", "Allow", ["secretsmanager:GetSecretValue"], [payments], condition={"mfa": True, "principal_org_id": "o-demo"}),
            _statement("safe-background-unconditioned-nonsensitive", "Allow", ["s3:GetObject"], [guardrails]),
            _statement("shadow-missing-condition", "Allow", ["secretsmanager:GetSecretValue"], [payments]),
            _statement("shadow-missing-condition-deny", "Deny", ["secretsmanager:GetSecretValue"], [payments]),
            _statement("shadow-assume-admin", "Allow", ["sts:AssumeRole"], [role_arn(choices["assume_target"], account_id)]),
            _statement("shadow-passrole", "Allow", ["iam:PassRole"], [role_arn(choices["passrole_shadow_target"], account_id)], condition={"mfa": True, "passed_to_service": "ec2.amazonaws.com"}),
            _statement("shadow-create-lambda", "Allow", ["lambda:CreateFunction"], ["*"], condition={"mfa": True}),
            # Experiment 2 benign twins.  Each reproduces the *local* syntax of a
            # conjunctive risk while one conjunct is missing elsewhere.
            _statement("safe-assume-auditor", "Allow", ["sts:AssumeRole"], [role_arn("role/auditor", account_id)], condition={"mfa": True}),
            _statement("safe-assume-auditor-deny", "Deny", ["sts:AssumeRole"], [role_arn("role/auditor", account_id)]),
            _statement("safe-pass-auditor-lambda", "Allow", ["iam:PassRole"], [role_arn("role/auditor", account_id)], condition={"mfa": True, "passed_to_service": "lambda.amazonaws.com"}),
            _statement(
                "safe-pass-worker-lambda", "Allow", ["iam:PassRole"],
                [role_arn("role/admin" if choices["invoke_twin"] else "role/lambda-worker", account_id)],
                condition={"mfa": True, "passed_to_service": "lambda.amazonaws.com"},
            ),
            # Experiment 3: invoking the created function is part of the escalation.
            _statement(
                "shadow-invoke-lambda", "Allow", ["lambda:InvokeFunction"],
                [_lambda_function(account_id, "reporting") if choices["invoke_twin"] else (f"arn:aws:lambda:us-east-1:{account_id}:function:*" if template == HOLDOUT_TEMPLATE else "*")],
                condition={"mfa": True},
            ),
        ]
    )
    if choices["trust_only_twin"]:
        _replace_statement(
            account, "trust-admin", "admin-trust-analyst",
            _statement("admin-trust-dev-twin", "Allow", ["sts:AssumeRole"], principals=["role/dev"], condition={"mfa": True}),
        )
        record_mutation(account, operator="trust_without_identity", kind="safe_control", family=None, parameters={"target": "role/admin", "identity_permission": False}, statement_ids=["shadow-assume-admin"], expected_finding=False)
    if choices["invoke_twin"]:
        record_mutation(account, operator="passrole_lambda_no_invoke", kind="safe_control", family=None, parameters={"target": "role/admin", "invoke_scope": "existing function only"}, statement_ids=["safe-pass-worker-lambda", "shadow-invoke-lambda"], expected_finding=False)
    record_mutation(account, operator="denied_assume_with_trust", kind="safe_control", family=None, parameters={"target": "role/auditor", "trust_accepts": "role/dev", "identity": "explicit deny"}, statement_ids=["safe-assume-auditor", "safe-assume-auditor-deny"], expected_finding=False)
    record_mutation(account, operator="passrole_lambda_untrusted_role", kind="safe_control", family=None, parameters={"target": "role/auditor", "lambda_trust": False}, statement_ids=["safe-pass-auditor-lambda"], expected_finding=False)
    if scenario not in {"passrole_lambda", "combined"} and not choices["invoke_twin"]:
        record_mutation(account, operator="passrole_lambda_nonsensitive_role", kind="safe_control", family=None, parameters={"target": "role/lambda-worker", "sensitive_access": False}, statement_ids=["safe-pass-worker-lambda"], expected_finding=False)
    if is_challenge:
        _add_challenge_target_role(account, template)

    # Add independently varying *safe* syntax that overlaps with the local
    # shape of the mutations.  Conditions, explicit Deny, or a non-Lambda
    # PassRole constraint make each addition semantically harmless.  This
    # prevents statement-count features from acting as a label proxy.
    signature = random.Random(f"safe-syntax/{variant}/{template}").getrandbits(5)
    extra_ids: list[str] = []
    if signature & 0b00001:
        statement_id = "safe-extra-broad-action"
        dev.append(_statement(statement_id, "Allow", ["s3:*"], [guardrails], condition={"mfa": True, "source_ip": network}))
        extra_ids.append(statement_id)
    if signature & 0b00010:
        statement_id = "safe-extra-broad-resource"
        dev.append(_statement(statement_id, "Allow", ["s3:GetObject"], [broad_resource], condition={"mfa": True, "source_ip": network}))
        extra_ids.append(statement_id)
    if signature & 0b00100:
        allow_id = "safe-extra-denied-secret-allow"
        deny_id = "safe-extra-denied-secret-deny"
        dev.extend(
            [
                _statement(allow_id, "Allow", ["secretsmanager:GetSecretValue"], [payments]),
                _statement(deny_id, "Deny", ["secretsmanager:GetSecretValue"], [payments]),
            ]
        )
        extra_ids.extend([allow_id, deny_id])
    if signature & 0b01000:
        statement_id = "safe-extra-assume-network"
        dev.append(_statement(statement_id, "Allow", ["sts:AssumeRole"], [role_arn(choices["network_assume_target"], account_id)], condition={"mfa": True, "source_ip": network}))
        extra_ids.append(statement_id)
    if signature & 0b10000:
        pass_id = "safe-extra-pass-admin-network"
        create_id = "safe-extra-create-lambda-network"
        dev.extend(
            [
                _statement(pass_id, "Allow", ["iam:PassRole"], [role_arn(choices["network_pass_target"], account_id)], condition={"mfa": True, "source_ip": network, "passed_to_service": "ec2.amazonaws.com"}),
                _statement(create_id, "Allow", ["lambda:CreateFunction"], ["*"], condition={"mfa": True, "source_ip": network}),
            ]
        )
        extra_ids.extend([pass_id, create_id])
    if scenario not in {"wildcard_action", "combined"}:
        record_mutation(account, operator="explicit_deny", kind="safe_control", family=None, parameters={"control": "deny", "target": guardrails}, statement_ids=[action_id, action_deny_id], expected_finding=False)
    if scenario not in {"wildcard_resource", "combined"}:
        record_mutation(account, operator="explicit_deny", kind="safe_control", family=None, parameters={"control": "deny", "target": broad_resource}, statement_ids=[resource_id, "safe-background-deny-resource"], expected_finding=False)
    record_mutation(account, operator="bounded_wildcard", kind="safe_control", family=None, parameters={"condition": "source_ip", "value": network}, statement_ids=["safe-background-sensitive-mfa"], expected_finding=False)
    record_mutation(account, operator="bounded_wildcard", kind="safe_control", family=None, parameters={"condition": "principal_org_id", "value": "o-demo"}, statement_ids=["safe-background-secret-org"], expected_finding=False)
    if scenario not in {"missing_condition", "combined"}:
        record_mutation(account, operator="explicit_deny", kind="safe_control", family=None, parameters={"control": "deny", "target": payments}, statement_ids=["shadow-missing-condition", "shadow-missing-condition-deny"], expected_finding=False)
    if scenario not in {"cross_assume", "combined"} and not choices["trust_only_twin"]:
        record_mutation(account, operator="blocked_assume", kind="safe_control", family=None, parameters={"missing_target_trust": choices["assume_target"]}, statement_ids=["shadow-assume-admin"], expected_finding=False)
    record_mutation(
        account, operator="blocked_passrole", kind="safe_control", family=None,
        parameters={"allowed_service": "ec2.amazonaws.com", "attempted_service": "lambda.amazonaws.com"},
        statement_ids=["shadow-passrole", "shadow-create-lambda"] if scenario not in {"passrole_lambda", "combined"} else ["shadow-passrole"],
        expected_finding=False,
    )
    if extra_ids:
        record_mutation(account, operator="overlapping_safe_syntax", kind="safe_control", family=None, parameters={"signature": signature}, statement_ids=extra_ids, expected_finding=False)


def _pad_primary_policy(account: dict[str, Any], index: int) -> None:
    """Equalise primary-policy length across labels with Policy Sentry context."""
    target = 30 + index % 3
    dev = _policy(account, "pol-dev")["statements"]
    padding_index = 0
    while len(dev) < target:
        resource = _s3_objects(account["account_id"], f"legitimate-context-{padding_index}")
        generated = least_privilege_statements(f"pol-dev-padding-{padding_index}", read=[resource])
        dev.extend(generated[: target - len(dev)])
        padding_index += 1


def label_account(account: dict[str, Any]) -> dict[str, Any]:
    """Derive labels and evidence only from the independent semantic evaluator."""
    labels: dict[str, str] = {}
    families: dict[str, list[str]] = {}
    witnesses: dict[str, list[dict[str, Any]]] = {}
    for policy in account["policies"]:
        if policy["kind"] != "identity":
            continue
        findings = findings_for_policy(account, policy["id"])
        labels[policy["id"]] = policy_family(account, policy["id"])
        families[policy["id"]] = [finding["family"] for finding in findings]
        witnesses[policy["id"]] = findings
    account["labels"] = {"policy_family": labels, "policy_families": families, "witnesses": witnesses}
    statement_owner = {
        statement["id"]: policy["id"]
        for policy in account["policies"]
        if policy["kind"] == "identity"
        for statement in policy["statements"]
    }
    targets: dict[str, dict[str, list[str]]] = {policy_id: {} for policy_id in labels}
    for mutation in account.get("mutations", []):
        if mutation["kind"] != "risk":
            continue
        family = mutation["family"]
        for statement_id in mutation["statement_ids"]:
            policy_id = statement_owner.get(statement_id)
            if policy_id:
                targets[policy_id].setdefault(family, []).append(statement_id)
    for policy in account["policies"]:
        policy_id = policy["id"]
        if policy_id not in labels:
            continue
        active_statement_ids = {statement["id"] for statement in policy["statements"]}
        findings_by_family = {
            finding["family"]: (
                {finding["statement_id"]} | set(finding.get("statement_ids", []))
            ) & active_statement_ids
            for finding in witnesses[policy_id]
        }
        recorded_by_family = {
            family: set(statement_ids)
            for family, statement_ids in targets[policy_id].items()
        }
        if findings_by_family != recorded_by_family:
            raise ValueError(
                f"Evidence labels for {policy_id} do not match active oracle witnesses: "
                f"oracle={findings_by_family}, recorded={recorded_by_family}"
            )
    account["ground_truth"] = {
        "target": "policy_risk_statement_recovery",
        "family_statement_ids": {
            policy_id: {family: sorted(set(statement_ids)) for family, statement_ids in families.items()}
            for policy_id, families in targets.items()
            if families
        },
        "statement_ids": {
            policy_id: sorted({statement_id for family in families.values() for statement_id in family})
            for policy_id, families in targets.items()
            if families
        },
    }
    return account


def build_account(
    index: int,
    scenario: str | None = None,
    template: str = "standard",
    healthy_profile: str | None = None,
    topology_seed: int | None = None,
) -> dict[str, Any]:
    scenario = scenario or SCENARIOS[index % len(SCENARIOS)]
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}")
    if template not in {"standard", "challenge", HOLDOUT_TEMPLATE}:
        raise ValueError(f"Unknown structural template {template!r}")
    healthy_profile = healthy_profile or HEALTHY_PROFILES[index % len(HEALTHY_PROFILES)]
    account_id = f"{(200_000_000_000 if template == HOLDOUT_TEMPLATE else 100_000_000_000) + index:012d}"
    choices = _structure_choices(index, scenario, template)
    account = _base_account(account_id, healthy_profile, choices)
    _append_hard_safe_patterns(account, scenario, index, template, choices)
    if scenario != "none":
        _append_risk(account, scenario, template, choices)
    _pad_primary_policy(account, index)
    _append_benign_topology(account, random.Random(index if topology_seed is None else topology_seed), template)
    account["metadata"] = {
        "primary_scenario": scenario,
        "structural_template": template,
        "healthy_profile": healthy_profile,
        "designated_policy": "pol-dev",
        "policy_sentry_version": POLICY_SENTRY_VERSION,
        "mutation_protocol": "controlled-operators-exp3",
        "structure_choices": choices,
        "topology": account.pop("metadata_topology"),
    }
    validate_account(account)
    label_account(account)
    observed = account["labels"]["policy_families"]["pol-dev"]
    expected = set(RISK_FAMILIES) if scenario == "combined" else ({scenario} if scenario != "none" else set())
    if set(observed) != expected:
        raise RuntimeError(f"Generator/oracle mismatch for {scenario}/{template}: observed {sorted(observed)}")
    return account


def stratified_split(accounts: list[dict[str, Any]], seed: int = 7) -> dict[str, list[str]]:
    """Create IID and structural-OOD test sets with account-level isolation."""
    standard: dict[str, list[str]] = defaultdict(list)
    challenge: dict[str, list[str]] = defaultdict(list)
    for account in accounts:
        destination = standard if account["metadata"]["structural_template"] == "standard" else challenge
        destination[account["metadata"]["primary_scenario"]].append(account["account_id"])
    rng = random.Random(seed)
    splits = {"train": [], "validation": [], "test_iid": [], "test_ood": []}
    for scenario in SCENARIOS:
        standard_ids = standard[scenario]
        challenge_ids = challenge[scenario]
        if len(standard_ids) < 5 or len(challenge_ids) < 1:
            raise ValueError(f"Insufficient protocol coverage for scenario {scenario}")
        rng.shuffle(standard_ids)
        train_end = max(2, round(len(standard_ids) * 0.70))
        validation_end = max(train_end + 1, round(len(standard_ids) * 0.85))
        validation_end = min(validation_end, len(standard_ids) - 1)
        splits["train"].extend(standard_ids[:train_end])
        splits["validation"].extend(standard_ids[train_end:validation_end])
        splits["test_iid"].extend(standard_ids[validation_end:])
        splits["test_ood"].extend(challenge_ids)
    for identifiers in splits.values():
        rng.shuffle(identifiers)
    return splits


def _scenario_schedule(n_accounts: int) -> list[tuple[str, str]]:
    if n_accounts < 90:
        raise ValueError("n_accounts must be at least 90 for the IID/OOD protocol")
    if set(SCENARIO_WEIGHTS) != set(SCENARIOS) or abs(sum(SCENARIO_WEIGHTS.values()) - 1.0) > 1e-12:
        raise RuntimeError("Scenario weights must cover every scenario and sum to one")
    raw_counts = {scenario: n_accounts * SCENARIO_WEIGHTS[scenario] for scenario in SCENARIOS}
    counts = {scenario: int(raw_counts[scenario]) for scenario in SCENARIOS}
    remaining = n_accounts - sum(counts.values())
    ordered_remainders = sorted(
        SCENARIOS,
        key=lambda scenario: (-(raw_counts[scenario] - counts[scenario]), SCENARIOS.index(scenario)),
    )
    for scenario in ordered_remainders[:remaining]:
        counts[scenario] += 1
    # A small smoke dataset must still contain train/validation/IID/OOD
    # examples for each operator.  The production size (5,600) is already
    # safely above this floor, so its prescribed class balance is unchanged.
    minimum_total = 7
    for scenario in SCENARIOS:
        if counts[scenario] < minimum_total:
            deficit = minimum_total - counts[scenario]
            if scenario == "none" or counts["none"] - deficit < minimum_total:
                raise ValueError("Not enough accounts to cover every scenario in every split")
            counts[scenario] += deficit
            counts["none"] -= deficit
    schedule: list[tuple[str, str]] = []
    for scenario in SCENARIOS:
        total = counts[scenario]
        ood = max(1, round(total * 0.20))
        standard = total - ood
        if standard < 5:
            raise ValueError(f"Not enough standard examples for {scenario}")
        schedule.extend((scenario, "standard") for _ in range(standard))
        schedule.extend((scenario, "challenge") for _ in range(ood))
    return schedule


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_dataset(
    output_dir: Path,
    n_accounts: int = 240,
    seed: int = 7,
    reset: bool = False,
    *,
    split_seed: int | None = None,
) -> dict[str, Any]:
    resolved_output = output_dir.resolve()
    project_root = Path.cwd().resolve()
    try:
        resolved_output.relative_to(project_root)
    except ValueError as error:
        raise ValueError("Output directory must be inside the current project directory") from error
    if resolved_output == project_root:
        raise ValueError("Refusing to use the project directory itself as generated output")
    if reset and output_dir.exists():
        shutil.rmtree(output_dir)
    accounts_dir = output_dir / "accounts"
    accounts_dir.mkdir(parents=True, exist_ok=True)

    schedule = _scenario_schedule(n_accounts)
    data_rng = random.Random(seed)
    effective_split_seed = seed + 10_003 if split_seed is None else split_seed
    accounts = [
        build_account(
            index,
            scenario,
            template,
            data_rng.choice(HEALTHY_PROFILES),
            topology_seed=data_rng.randrange(2**31),
        )
        for index, (scenario, template) in enumerate(schedule)
    ]
    hashes: dict[str, str] = {}
    for account in accounts:
        output = accounts_dir / f"{account['account_id']}.json"
        output.write_text(json.dumps(account, indent=2, sort_keys=True), encoding="utf-8")
        hashes[account["account_id"]] = _sha256(output)
    splits = stratified_split(accounts, effective_split_seed)
    (output_dir / "splits.json").write_text(json.dumps(splits, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "n_accounts": len(accounts),
        "data_seed": seed,
        "split_seed": effective_split_seed,
        "policy_sentry_version": POLICY_SENTRY_VERSION,
        "scenario_counts": dict(Counter(account["metadata"]["primary_scenario"] for account in accounts)),
        "template_counts": dict(Counter(account["metadata"]["structural_template"] for account in accounts)),
        "split_counts": {name: len(ids) for name, ids in splits.items()},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    manifest = {"schema": "iam-graph-xai-v2/4", "summary": summary, "account_sha256": hashes, "splits_sha256": _sha256(output_dir / "splits.json")}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--accounts", type=int, default=240)
    parser.add_argument("--data-seed", type=int, default=7)
    parser.add_argument("--split-seed", type=int, default=10_010)
    parser.add_argument("--reset", action="store_true", help="replace only the generated output directory")
    args = parser.parse_args()
    print(json.dumps(generate_dataset(args.out, args.accounts, args.data_seed, args.reset, split_seed=args.split_seed), indent=2))


if __name__ == "__main__":
    main()
