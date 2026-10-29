from config import RISK_FAMILIES
from generator import build_account
from semantics import (
    can_assume,
    can_create_lambda_with_role,
    condition_matches,
    findings_for_policy,
    identity_decision,
    is_broad_resource_pattern,
    role_arn,
)


def test_explicit_deny_overrides_matching_allow() -> None:
    account = build_account(0, "none")
    allowed, witness = identity_decision(
        account,
        "role/dev",
        "s3:GetObject",
        f"arn:aws:s3:::{account['account_id']}-guardrails/*",
        {"mfa": True},
    )
    assert not allowed
    assert "shadow-wildcard-action" in witness["allow_statement_ids"]
    assert "safe-background-deny-any" in witness["deny_statement_ids"]


def test_cross_account_style_assume_role_needs_target_trust() -> None:
    blocked = build_account(3, "none")
    allowed, _ = can_assume(blocked, "role/dev", "role/admin", {"mfa": True})
    assert not allowed

    reachable = build_account(4, "cross_assume")
    allowed, witness = can_assume(reachable, "role/dev", "role/admin", {"mfa": True})
    assert allowed
    assert witness["identity_permission"]["allow_statement_ids"] == ["shadow-assume-admin"]
    assert witness["trust_permission"]["allow_statement_ids"] == ["admin-trust-dev"]
    assert role_arn("role/admin", reachable["account_id"]) == f"arn:aws:iam::{reachable['account_id']}:role/admin"


def test_oracle_labels_only_effective_findings() -> None:
    for family in RISK_FAMILIES:
        account = build_account(10, family)
        findings = findings_for_policy(account, "pol-dev")
        assert [finding["family"] for finding in findings] == [family]

    for index in range(4):
        account = build_account(index, "none")
        assert findings_for_policy(account, "pol-dev") == []

    combined = build_account(20, "combined", "challenge")
    assert {finding["family"] for finding in findings_for_policy(combined, "pol-dev")} == set(RISK_FAMILIES)


def test_normal_aws_secret_suffix_is_not_an_account_wide_wildcard() -> None:
    assert not is_broad_resource_pattern("arn:aws:secretsmanager:us-east-1:123456789012:secret:payments-*")
    assert not is_broad_resource_pattern("arn:aws:s3:::123456789012-application/*")
    assert is_broad_resource_pattern("arn:aws:s3:::123456789012-*")


def test_restricted_conditions_protect_against_an_untrusted_context() -> None:
    office_only = {"mfa": True, "source_ip": "10.10.0.0/16", "principal_org_id": "o-demo"}
    assert condition_matches(office_only, {"mfa": True, "source_ip": "10.10.4.9", "principal_org_id": "o-demo"})
    assert not condition_matches(office_only, {"mfa": True, "source_ip": "203.0.113.4", "principal_org_id": "o-demo"})
    assert not condition_matches(office_only, {"mfa": True, "source_ip": "10.10.4.9", "principal_org_id": "o-other"})


def test_passrole_lambda_requires_the_two_permissions_and_lambda_service_constraint() -> None:
    account = build_account(15, "passrole_lambda")
    allowed, witness = can_create_lambda_with_role(
        account,
        "role/dev",
        "role/admin",
        {"mfa": True, "passed_to_service": "lambda.amazonaws.com"},
    )
    assert allowed
    assert witness["passrole_permission"]["allow_statement_ids"] == ["risk-pass-admin-role"]
    assert witness["lambda_create_permission"]["allow_statement_ids"] == ["risk-create-lambda"]

    safe = build_account(3, "none")
    blocked, _ = can_create_lambda_with_role(
        safe,
        "role/dev",
        "role/admin",
        {"mfa": True, "passed_to_service": "lambda.amazonaws.com"},
    )
    assert not blocked


def test_passrole_to_a_role_that_lambda_cannot_assume_is_not_an_escalation() -> None:
    """Experiment 2: Lambda must be trusted by the passed role (``role/auditor`` is not)."""
    account = build_account(3, "none")
    context = {"mfa": True, "passed_to_service": "lambda.amazonaws.com"}
    allowed, witness = can_create_lambda_with_role(account, "role/dev", "role/auditor", context)
    assert witness["passrole_permission"]["allow_statement_ids"] == ["safe-pass-auditor-lambda"]
    assert witness["lambda_create_permission"]["allow_statement_ids"]
    assert not witness["lambda_service_trust"]["allow_statement_ids"]
    assert not allowed


def test_passrole_to_a_lambda_role_without_sensitive_access_is_not_a_finding() -> None:
    account = build_account(3, "none")
    context = {"mfa": True, "passed_to_service": "lambda.amazonaws.com"}
    allowed, _ = can_create_lambda_with_role(account, "role/dev", "role/lambda-worker", context)
    assert allowed
    assert findings_for_policy(account, "pol-dev") == []


def test_trust_alone_does_not_make_role_assumption_reachable() -> None:
    """``role/auditor`` trusts ``role/dev`` but an explicit Deny blocks the identity half."""
    account = build_account(3, "none")
    allowed, witness = can_assume(account, "role/dev", "role/auditor", {"mfa": True})
    assert witness["trust_permission"]["allow_statement_ids"] == ["auditor-trust-dev"]
    assert witness["identity_permission"]["deny_statement_ids"] == ["safe-assume-auditor-deny"]
    assert not allowed


def test_cross_assume_keeps_the_lambda_trust_of_the_target_role() -> None:
    account = build_account(4, "combined")
    trust = next(policy for policy in account["policies"] if policy["id"] == "trust-admin")
    assert {statement["id"] for statement in trust["statements"]} == {"admin-trust-dev", "admin-trust-lambda"}
    assert {finding["family"] for finding in findings_for_policy(account, "pol-dev")} == set(RISK_FAMILIES)


def test_exp3_passrole_requires_invoking_the_new_function() -> None:
    account = next(build_account(i, "none") for i in range(200) if build_account(i, "none")["metadata"]["structure_choices"]["invoke_twin"])
    context = {"mfa": True, "passed_to_service": "lambda.amazonaws.com"}
    allowed, witness = can_create_lambda_with_role(account, "role/dev", "role/admin", context)
    assert witness["passrole_permission"]["allow_statement_ids"] == ["safe-pass-worker-lambda"]
    assert witness["lambda_service_trust"]["allow_statement_ids"]
    assert not witness["lambda_invoke_permission"]["allow_statement_ids"]
    assert not allowed
    assert findings_for_policy(account, "pol-dev") == []
    risky = build_account(15, "passrole_lambda")
    assert "shadow-invoke-lambda" in risky["ground_truth"]["statement_ids"]["pol-dev"]


def test_exp3_trust_without_identity_is_safe() -> None:
    account = next(build_account(i, "none") for i in range(200) if build_account(i, "none")["metadata"]["structure_choices"]["trust_only_twin"])
    trust = next(p for p in account["policies"] if p["id"] == "trust-admin")
    assert any("role/dev" in s["principals"] for s in trust["statements"])
    allowed, _ = can_assume(account, "role/dev", "role/admin", {"mfa": True})
    assert not allowed
    assert findings_for_policy(account, "pol-dev") == []


def test_exp3_training_actions_vary_and_ood_action_is_held_out() -> None:
    standard = {build_account(i, "missing_condition")["metadata"]["structure_choices"]["missing_condition_action"] for i in range(40)}
    assert len(standard) > 1 and "s3:PutObject" not in standard
    assert build_account(3, "missing_condition", "challenge")["metadata"]["structure_choices"]["missing_condition_action"] == "s3:PutObject"
