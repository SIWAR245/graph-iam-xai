"""A small, explicit and testable subset of AWS IAM semantics.

Supported: identity policies, role trust policies, explicit Deny, wildcard
matching, a deliberately small condition language, and an explicit
``iam:PassRole`` + Lambda escalation rule.

Trust-policy interpretation.  A trust statement listing ``role/dev`` is read
as the AWS pattern ``"Principal": {"AWS": "arn:aws:iam::<account>:root"}``
restricted by ``"Condition": {"ArnEquals": {"aws:PrincipalArn": <role/dev ARN>}}``.
Under this pattern AWS requires *both* the trust statement and an
identity-based ``sts:AssumeRole`` Allow, even within one account.  (When a
trust policy names a same-account principal ARN directly in ``Principal``,
AWS does not require the identity-side Allow; that variant is out of scope.)
Service principals such as ``service/lambda.amazonaws.com`` are matched
directly, as in ``"Principal": {"Service": "lambda.amazonaws.com"}``.

The compact condition keys map to AWS keys as follows: ``mfa`` →
``aws:MultiFactorAuthPresent``, ``source_ip`` → ``aws:SourceIp``,
``principal_org_id`` → ``aws:PrincipalOrgID`` and ``passed_to_service`` →
``iam:PassedToService``. The module deliberately does not
claim to implement SCPs, resource policies, permission boundaries, sessions,
or arbitrary IAM conditions.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from ipaddress import ip_address, ip_network
import re
from typing import Any


LAMBDA_SERVICE_PRINCIPAL = "service/lambda.amazonaws.com"


def role_arn(principal_id: str, account_id: str = "000000000000") -> str:
    """Return the canonical role ARN used by this reproducible dataset."""
    if not principal_id.startswith("role/"):
        raise ValueError(f"Expected a role id, received {principal_id!r}")
    return f"arn:aws:iam::{account_id}:role/{principal_id.removeprefix('role/')}"


def _matches(patterns: list[str], value: str) -> bool:
    return any(fnmatchcase(value, pattern) for pattern in patterns)


def action_matches_resource_service(action: str, resource: str) -> bool:
    """Reject impossible action/resource pairs in the supported IAM subset.

    A wildcard Resource in an S3 statement must not accidentally authorise an
    S3 API against a Secrets Manager ARN merely because both strings match a
    glob.  ``sts:AssumeRole`` is the explicit exception: it targets an IAM role
    ARN. This is intentionally a compact guard, not a full AWS service model.
    """
    if resource == "*" or not resource.startswith("arn:"):
        return True
    resource_parts = resource.split(":", 5)
    if len(resource_parts) < 3:
        return False
    action_service = action.split(":", 1)[0].lower()
    resource_service = resource_parts[2].lower()
    return action_service == resource_service or (action_service == "sts" and resource_service == "iam")


def condition_matches(condition: dict[str, Any] | None, context: dict[str, Any]) -> bool:
    """Evaluate the intentionally small condition language.

    These compact keys are data-model conventions, not a claim that every AWS
    IAM condition operator is implemented: ``mfa`` (boolean), ``source_ip``
    (an IP or CIDR), ``principal_org_id`` and ``passed_to_service`` (exact
    strings). Missing context never satisfies a required condition.
    """
    if condition is None:
        return True
    unsupported = set(condition) - {"mfa", "source_ip", "principal_org_id", "passed_to_service"}
    if unsupported:
        raise ValueError(f"Unsupported condition keys: {sorted(unsupported)}")
    if "mfa" in condition and bool(context.get("mfa", False)) is not bool(condition["mfa"]):
        return False
    if "principal_org_id" in condition and context.get("principal_org_id") != condition["principal_org_id"]:
        return False
    if "passed_to_service" in condition and context.get("passed_to_service") != condition["passed_to_service"]:
        return False
    if "source_ip" in condition:
        source_ip = context.get("source_ip")
        if not isinstance(source_ip, str):
            return False
        try:
            if ip_address(source_ip) not in ip_network(condition["source_ip"], strict=False):
                return False
        except ValueError:
            return False
    return True


def policy_by_id(account: dict[str, Any], policy_id: str) -> dict[str, Any]:
    for policy in account["policies"]:
        if policy["id"] == policy_id:
            return policy
    raise KeyError(f"Policy {policy_id!r} does not exist")


def principal_by_id(account: dict[str, Any], principal_id: str) -> dict[str, Any]:
    for principal in account["principals"]:
        if principal["id"] == principal_id:
            return principal
    raise KeyError(f"Principal {principal_id!r} does not exist")


def attached_identity_policies(account: dict[str, Any], principal_id: str) -> list[dict[str, Any]]:
    principal = principal_by_id(account, principal_id)
    return [policy_by_id(account, policy_id) for policy_id in principal.get("attached_policies", [])]


def _matching_identity_statements(
    account: dict[str, Any], principal_id: str, action: str, resource: str, context: dict[str, Any]
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for policy in attached_identity_policies(account, principal_id):
        if policy["kind"] != "identity":
            continue
        for statement in policy["statements"]:
            if (
                _matches(statement.get("actions", []), action)
                and _matches(statement.get("resources", []), resource)
                and action_matches_resource_service(action, resource)
                and condition_matches(statement.get("condition"), context)
            ):
                matches.append({**statement, "policy_id": policy["id"]})
    return matches


def identity_decision(
    account: dict[str, Any], principal_id: str, action: str, resource: str, context: dict[str, Any] | None = None
) -> tuple[bool, dict[str, Any]]:
    """Evaluate identity policies. An explicit Deny always overrides an Allow."""
    context = context or {}
    matches = _matching_identity_statements(account, principal_id, action, resource, context)
    denies = [statement for statement in matches if statement["effect"] == "Deny"]
    allows = [statement for statement in matches if statement["effect"] == "Allow"]
    witness = {
        "principal": principal_id,
        "action": action,
        "resource": resource,
        "allow_statement_ids": [statement["id"] for statement in allows],
        "deny_statement_ids": [statement["id"] for statement in denies],
    }
    return bool(allows) and not bool(denies), witness


def trust_decision(
    account: dict[str, Any], source_principal: str, target_role: str, context: dict[str, Any] | None = None
) -> tuple[bool, dict[str, Any]]:
    """Evaluate the target role's trust policy for sts:AssumeRole."""
    context = context or {}
    target = principal_by_id(account, target_role)
    if target["type"] != "role" or not target.get("trust_policy"):
        return False, {"target_role": target_role, "allow_statement_ids": [], "deny_statement_ids": []}

    policy = policy_by_id(account, target["trust_policy"])
    matches = [
        statement
        for statement in policy["statements"]
        if _matches(statement.get("actions", []), "sts:AssumeRole")
        and _matches(statement.get("principals", []), source_principal)
        and condition_matches(statement.get("condition"), context)
    ]
    denies = [statement for statement in matches if statement["effect"] == "Deny"]
    allows = [statement for statement in matches if statement["effect"] == "Allow"]
    return bool(allows) and not bool(denies), {
        "source_principal": source_principal,
        "target_role": target_role,
        "trust_policy": policy["id"],
        "allow_statement_ids": [statement["id"] for statement in allows],
        "deny_statement_ids": [statement["id"] for statement in denies],
    }


def can_assume(
    account: dict[str, Any], source_principal: str, target_role: str, context: dict[str, Any] | None = None
) -> tuple[bool, dict[str, Any]]:
    """Require both the caller identity permission and target role trust."""
    context = context or {}
    target_resource = role_arn(target_role, account["account_id"])
    identity_allowed, identity_witness = identity_decision(
        account, source_principal, "sts:AssumeRole", target_resource, context
    )
    trust_allowed, trust_witness = trust_decision(account, source_principal, target_role, context)
    return identity_allowed and trust_allowed, {
        "source_principal": source_principal,
        "target_role": target_role,
        "identity_permission": identity_witness,
        "trust_permission": trust_witness,
    }


def can_create_lambda_with_role(
    account: dict[str, Any], source_principal: str, target_role: str, context: dict[str, Any] | None = None
) -> tuple[bool, dict[str, Any]]:
    """Model the minimal escalation primitive used in this corpus.

    A principal that can both pass a privileged role to Lambda and create a
    Lambda function can cause code running under that role to use its sensitive
    permissions. This is intentionally a narrowly stated rule, not a general
    simulation of Lambda or all AWS ``PassRole`` behaviour.

    The passed role must also trust the Lambda service principal: AWS
    rejects ``lambda:CreateFunction`` with an execution role that Lambda cannot
    assume, so a PassRole permission towards such a role is not exploitable
    through Lambda.
    """
    context = context or {}
    target_resource = role_arn(target_role, account["account_id"])
    pass_allowed, pass_witness = identity_decision(account, source_principal, "iam:PassRole", target_resource, context)
    create_allowed, create_witness = identity_decision(account, source_principal, "lambda:CreateFunction", "*", context)
    lambda_trusted, lambda_trust_witness = trust_decision(account, LAMBDA_SERVICE_PRINCIPAL, target_role, {})
    return pass_allowed and create_allowed and lambda_trusted, {
        "source_principal": source_principal,
        "target_role": target_role,
        "passrole_permission": pass_witness,
        "lambda_create_permission": create_witness,
        "lambda_service_trust": lambda_trust_witness,
    }


def is_broad_action_pattern(action: str) -> bool:
    """An action family such as ``s3:*`` is broad; exact API calls are not."""
    return "*" in action


def is_broad_resource_pattern(resource: str) -> bool:
    """Distinguish broad scope from normal ARN suffix patterns.

    ``bucket/*`` scopes access to one named S3 bucket and
    ``secret:name-*`` is AWS's normal way to address a Secrets Manager secret
    whose final six-character suffix is generated by the service. Neither is
    treated as an account-wide wildcard in this project.
    """
    if resource == "*":
        return True
    if resource.startswith("arn:aws:s3:::"):
        bucket = resource.removeprefix("arn:aws:s3:::").split("/", 1)[0]
        return "*" in bucket
    if resource.startswith("arn:aws:secretsmanager:") and ":secret:" in resource:
        secret_name = resource.split(":secret:", 1)[1]
        return not bool(re.fullmatch(r"[^*]+-\*", secret_name)) and "*" in secret_name
    return "*" in resource


def _statement_is_wildcard_action(statement: dict[str, Any]) -> bool:
    return any("*" in action for action in statement.get("actions", []))


def _statement_is_wildcard_resource(statement: dict[str, Any]) -> bool:
    return any(is_broad_resource_pattern(resource) for resource in statement.get("resources", []))


def _attached_principals(account: dict[str, Any], policy_id: str) -> list[str]:
    return [
        principal["id"]
        for principal in account["principals"]
        if policy_id in principal.get("attached_policies", [])
    ]


def _first_effective_access(
    account: dict[str, Any], policy_id: str, action: str, resource: str, context: dict[str, Any]
) -> tuple[str, dict[str, Any]] | None:
    for principal_id in _attached_principals(account, policy_id):
        permitted, witness = identity_decision(account, principal_id, action, resource, context)
        if permitted:
            return principal_id, witness
    return None


def _sensitive_accesses(account: dict[str, Any], principal_id: str, context: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    results: list[tuple[str, str, dict[str, Any]]] = []
    for resource in account["sensitive_resources"]:
        for action in ("s3:GetObject", "s3:PutObject", "secretsmanager:GetSecretValue"):
            permitted, witness = identity_decision(account, principal_id, action, resource, context)
            if permitted:
                results.append((action, resource, witness))
    return results


def findings_for_policy(account: dict[str, Any], policy_id: str) -> list[dict[str, Any]]:
    """Return only risks that are semantically reachable under this IAM subset.

    The returned witness contains the permissions that make the finding true;
    it is generated from evaluator results rather than an injection label.
    """
    policy = policy_by_id(account, policy_id)
    if policy["kind"] != "identity":
        return []

    findings: list[dict[str, Any]] = []
    mfa_context = {"mfa": True}
    for statement in policy["statements"]:
        if statement["effect"] != "Allow":
            continue

        if _statement_is_wildcard_action(statement) and not _statement_is_wildcard_resource(statement):
            for resource in statement["resources"]:
                if not (
                    _matches(statement.get("actions", []), "s3:GetObject")
                    and _matches(statement.get("resources", []), resource)
                    and action_matches_resource_service("s3:GetObject", resource)
                    and condition_matches(statement.get("condition"), mfa_context)
                ):
                    continue
                candidate = _first_effective_access(account, policy_id, "s3:GetObject", resource, mfa_context)
                if candidate:
                    principal, permission = candidate
                    findings.append({
                        "family": "wildcard_action",
                        "policy_id": policy_id,
                        "statement_id": statement["id"],
                        "principal": principal,
                        "action": "s3:GetObject",
                        "resource": resource,
                        "permission_witness": permission,
                    })
                    break

        if _statement_is_wildcard_resource(statement) and not _statement_is_wildcard_action(statement):
            for resource in account["sensitive_resources"]:
                for action in statement["actions"]:
                    if not (
                        _matches(statement.get("resources", []), resource)
                        and action_matches_resource_service(action, resource)
                        and condition_matches(statement.get("condition"), mfa_context)
                    ):
                        continue
                    candidate = _first_effective_access(account, policy_id, action, resource, mfa_context)
                    if candidate:
                        principal, permission = candidate
                        findings.append({
                            "family": "wildcard_resource",
                            "policy_id": policy_id,
                            "statement_id": statement["id"],
                            "principal": principal,
                            "action": action,
                            "resource": resource,
                            "permission_witness": permission,
                        })
                        break
                else:
                    continue
                break

        if statement.get("condition") is None and not _statement_is_wildcard_resource(statement):
            for resource in set(statement.get("resources", [])).intersection(account["sensitive_resources"]):
                for action in statement["actions"]:
                    if action == "*":
                        continue
                    candidate = _first_effective_access(account, policy_id, action, resource, {})
                    if candidate:
                        principal, permission = candidate
                        findings.append({
                            "family": "missing_condition",
                            "policy_id": policy_id,
                            "statement_id": statement["id"],
                            "principal": principal,
                            "action": action,
                            "resource": resource,
                            "permission_witness": permission,
                        })
                        break
                else:
                    continue
                break

        if _matches(statement.get("actions", []), "sts:AssumeRole"):
            # Do not attribute a reachable route to a restrictive lookalike
            # merely because another statement in the same policy provides
            # the effective permission.
            if not condition_matches(statement.get("condition"), mfa_context):
                continue
            for role in (principal for principal in account["principals"] if principal["type"] == "role"):
                target_role = role["id"]
                target_resource = role_arn(target_role, account["account_id"])
                if not _matches(statement.get("resources", []), target_resource):
                    continue
                for source_principal in _attached_principals(account, policy_id):
                    assumed, assume_witness = can_assume(account, source_principal, target_role, mfa_context)
                    if not assumed:
                        continue
                    sensitive = _sensitive_accesses(account, target_role, mfa_context)
                    if sensitive:
                        action, resource, target_witness = sensitive[0]
                        findings.append({
                            "family": "cross_assume",
                            "policy_id": policy_id,
                            "statement_id": statement["id"],
                            "source_principal": source_principal,
                            "target_role": target_role,
                            "target_action": action,
                            "target_resource": resource,
                            "assume_witness": assume_witness,
                            "target_permission_witness": target_witness,
                        })
                        break
                else:
                    continue
                break

    # ``iam:PassRole`` and ``lambda:CreateFunction`` are a two-statement,
    # multi-hop primitive. The complete witness must be reachable and must use
    # statements owned by the policy currently being labelled.
    policy_statement_ids = {statement["id"] for statement in policy["statements"]}
    passrole_statements = [
        statement
        for statement in policy["statements"]
        if statement["effect"] == "Allow" and "iam:PassRole" in statement.get("actions", [])
    ]
    lambda_statements = [
        statement
        for statement in policy["statements"]
        if statement["effect"] == "Allow" and "lambda:CreateFunction" in statement.get("actions", [])
    ]
    if passrole_statements and lambda_statements:
        lambda_context = {"mfa": True, "passed_to_service": "lambda.amazonaws.com"}
        for source_principal in _attached_principals(account, policy_id):
            for role in (principal for principal in account["principals"] if principal["type"] == "role"):
                target_role = role["id"]
                target_resource = role_arn(target_role, account["account_id"])
                matching_passrole = [
                    statement
                    for statement in passrole_statements
                    if _matches(statement.get("resources", []), target_resource)
                    and condition_matches(statement.get("condition"), lambda_context)
                ]
                matching_lambda = [
                    statement
                    for statement in lambda_statements
                    if condition_matches(statement.get("condition"), lambda_context)
                ]
                if not matching_passrole or not matching_lambda:
                    continue
                escalates, escalation_witness = can_create_lambda_with_role(
                    account, source_principal, target_role, lambda_context
                )
                if not escalates:
                    continue
                pass_ids = set(escalation_witness["passrole_permission"]["allow_statement_ids"])
                create_ids = set(escalation_witness["lambda_create_permission"]["allow_statement_ids"])
                if not (pass_ids & policy_statement_ids and create_ids & policy_statement_ids):
                    continue
                sensitive = _sensitive_accesses(account, target_role, mfa_context)
                if not sensitive:
                    continue
                action, resource, target_witness = sensitive[0]
                findings.append(
                    {
                        "family": "passrole_lambda",
                        "policy_id": policy_id,
                        "statement_id": matching_passrole[0]["id"],
                        "statement_ids": [matching_passrole[0]["id"], matching_lambda[0]["id"]],
                        "source_principal": source_principal,
                        "target_role": target_role,
                        "target_action": action,
                        "target_resource": resource,
                        "escalation_witness": escalation_witness,
                        "target_permission_witness": target_witness,
                    }
                )
                break
            else:
                continue
            break

    # One witness per family makes policy labels unambiguous and deterministic.
    unique: dict[str, dict[str, Any]] = {}
    for finding in findings:
        unique.setdefault(finding["family"], finding)
    return [unique[family] for family in sorted(unique)]


def policy_family(account: dict[str, Any], policy_id: str) -> str:
    findings = findings_for_policy(account, policy_id)
    return findings[0]["family"] if findings else "none"
