"""Validate the compact account format before it reaches the IAM oracle."""

from __future__ import annotations

from typing import Any

from mutations import RISK_OPERATORS, SAFE_OPERATORS


_CONDITION_TYPES = {
    "mfa": bool,
    "source_ip": str,
    "principal_org_id": str,
    "passed_to_service": str,
}


def validate_account(account: dict[str, Any]) -> None:
    required = {"account_id", "sensitive_resources", "principals", "policies"}
    missing = required - set(account)
    if missing:
        raise ValueError(f"Account lacks required keys: {sorted(missing)}")
    if not isinstance(account["account_id"], str) or not account["account_id"]:
        raise ValueError("account_id must be a nonempty string")
    if not all(isinstance(resource, str) and resource for resource in account["sensitive_resources"]):
        raise ValueError("sensitive_resources must contain nonempty strings")

    principal_ids = [principal.get("id") for principal in account["principals"]]
    if len(principal_ids) != len(set(principal_ids)) or any(not isinstance(value, str) or not value for value in principal_ids):
        raise ValueError("Principal ids must be unique nonempty strings")
    policy_ids = [policy.get("id") for policy in account["policies"]]
    if len(policy_ids) != len(set(policy_ids)) or any(not isinstance(value, str) or not value for value in policy_ids):
        raise ValueError("Policy ids must be unique nonempty strings")
    policies = {policy["id"]: policy for policy in account["policies"]}

    for principal in account["principals"]:
        if principal.get("type") not in {"user", "role", "service"}:
            raise ValueError(f"Invalid principal type for {principal['id']}")
        if principal["type"] == "service" and (principal.get("attached_policies") or "trust_policy" in principal):
            raise ValueError(f"Service principal {principal['id']} cannot own policies")
        for policy_id in principal.get("attached_policies", []):
            if policy_id not in policies or policies[policy_id].get("kind") != "identity":
                raise ValueError(f"{principal['id']} attaches a missing or non-identity policy {policy_id}")
        if "trust_policy" in principal:
            trust_id = principal["trust_policy"]
            if principal["type"] != "role" or trust_id not in policies or policies[trust_id].get("kind") != "trust":
                raise ValueError(f"Invalid trust policy reference on {principal['id']}")
            if policies[trust_id].get("owner") != principal["id"]:
                raise ValueError(f"Trust policy {trust_id} is not owned by {principal['id']}")

    statement_ids: set[str] = set()
    for policy in account["policies"]:
        if policy.get("kind") not in {"identity", "trust"}:
            raise ValueError(f"Invalid policy kind for {policy['id']}")
        if policy["kind"] == "trust" and policy.get("owner") not in principal_ids:
            raise ValueError(f"Trust policy {policy['id']} has an unknown owner")
        for statement in policy.get("statements", []):
            statement_id = statement.get("id")
            if not isinstance(statement_id, str) or not statement_id or statement_id in statement_ids:
                raise ValueError("Statement ids must be globally unique nonempty strings")
            statement_ids.add(statement_id)
            if statement.get("effect") not in {"Allow", "Deny"}:
                raise ValueError(f"Statement {statement_id} has an invalid effect")
            if not statement.get("actions") or not all(isinstance(action, str) for action in statement["actions"]):
                raise ValueError(f"Statement {statement_id} needs one or more actions")
            if policy["kind"] == "identity":
                if not statement.get("resources") or "principals" in statement:
                    raise ValueError(f"Identity statement {statement_id} needs resources and no principals")
            else:
                if not statement.get("principals") or "resources" in statement:
                    raise ValueError(f"Trust statement {statement_id} needs principals and no resources")
                unknown = set(statement["principals"]) - set(principal_ids)
                if unknown:
                    raise ValueError(f"Trust statement {statement_id} names unknown principals: {sorted(unknown)}")
            condition = statement.get("condition")
            if condition is not None:
                if not isinstance(condition, dict) or not condition or set(condition) - set(_CONDITION_TYPES):
                    raise ValueError(f"Statement {statement_id} has an unsupported condition")
                invalid = [
                    key
                    for key, value in condition.items()
                    if not isinstance(value, _CONDITION_TYPES[key]) or (isinstance(value, str) and not value)
                ]
                if invalid:
                    raise ValueError(f"Statement {statement_id} has invalid condition values: {sorted(invalid)}")

    mutations = account.get("mutations", [])
    if not isinstance(mutations, list):
        raise ValueError("mutations must be a list when provided")
    for mutation in mutations:
        if not isinstance(mutation, dict) or mutation.get("kind") not in {"risk", "safe_control"}:
            raise ValueError("Each mutation needs a valid kind")
        catalogue = RISK_OPERATORS if mutation["kind"] == "risk" else SAFE_OPERATORS
        if mutation.get("operator") not in catalogue:
            raise ValueError(f"Unknown mutation operator {mutation.get('operator')!r}")
        if mutation["kind"] == "risk" and not isinstance(mutation.get("family"), str):
            raise ValueError("Risk mutations require a family")
        if not isinstance(mutation.get("parameters"), dict) or not isinstance(mutation.get("expected_finding"), bool):
            raise ValueError("Mutation parameters and expected_finding are required")
        introduced = mutation.get("statement_ids")
        if not isinstance(introduced, list) or not introduced or any(value not in statement_ids for value in introduced):
            raise ValueError("Mutation statement_ids must refer to known statements")
