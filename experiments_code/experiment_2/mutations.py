"""Controlled, declarative mutation catalogue for the synthetic corpus.

Each generated account stores the applied operator, its parameters, the
statements it introduced and the expected semantic outcome.  The oracle never
uses this metadata to make a decision: it exists solely for auditability and
for measuring whether an explanation recovers the injected ground truth.
"""

from __future__ import annotations

from typing import Any


RISK_OPERATORS = {
    "wildcard_action": "replace_a_scoped_action_with_service_or_global_wildcard",
    "wildcard_resource": "expand_a_scoped_resource_to_account_or_global_wildcard",
    "missing_condition": "remove_a_required_security_condition_from_sensitive_access",
    "cross_assume": "connect_source_permission_and_target_role_trust",
    "passrole_lambda": "combine_iam_passrole_and_lambda_create_function",
}

SAFE_OPERATORS = {
    "bounded_wildcard": "retain_wildcard_syntax_but_require_protective_context",
    "explicit_deny": "override_a_matching_allow_with_an_explicit_deny",
    "blocked_assume": "assume_role_permission_towards_a_role_whose_trust_does_not_accept_the_source",
    "blocked_passrole": "restrict_iam_passrole_to_a_non_lambda_service",
    "overlapping_safe_syntax": "vary_safe_local_syntax_independently_of_the_risk_label",
    "denied_assume_with_trust": "target_trust_accepts_the_source_but_an_explicit_deny_blocks_the_identity_half",
    "passrole_lambda_untrusted_role": "lambda_scoped_passrole_to_a_sensitive_role_that_lambda_cannot_assume",
    "passrole_lambda_nonsensitive_role": "lambda_scoped_passrole_to_a_lambda_role_without_sensitive_access",
}


def record_mutation(
    account: dict[str, Any],
    *,
    operator: str,
    kind: str,
    family: str | None,
    parameters: dict[str, Any],
    statement_ids: list[str],
    expected_finding: bool,
) -> None:
    """Append a serialisable mutation record after validating its catalogue id."""
    catalogue = RISK_OPERATORS if kind == "risk" else SAFE_OPERATORS
    if kind not in {"risk", "safe_control"}:
        raise ValueError(f"Unknown mutation kind {kind!r}")
    if operator not in catalogue:
        raise ValueError(f"Unknown {kind} operator {operator!r}")
    if kind == "risk" and not family:
        raise ValueError("A risk mutation must name its expected family")
    account.setdefault("mutations", []).append(
        {
            "operator": operator,
            "kind": kind,
            "family": family,
            "parameters": parameters,
            "statement_ids": statement_ids,
            "expected_finding": expected_finding,
        }
    )
