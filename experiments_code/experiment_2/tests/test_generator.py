import json
from pathlib import Path

import pytest

from audit import audit_dataset
from config import RISK_FAMILIES
from generator import SCENARIO_WEIGHTS, build_account, generate_dataset
from policy_sentry_adapter import least_privilege_statements
from validation import validate_account


def test_dataset_is_oracle_audited_and_account_split() -> None:
    output = Path("test-generated-data")
    summary = generate_dataset(output, n_accounts=90, reset=True)
    report = audit_dataset(output)
    splits = json.loads((output / "splits.json").read_text(encoding="utf-8"))
    all_ids = [account_id for split in splits.values() for account_id in split]
    assert summary["n_accounts"] == 90
    assert report["ok"]
    assert len(all_ids) == len(set(all_ids)) == 90
    assert set(splits) == {"train", "validation", "test_iid", "test_ood"}
    assert all(account_id.startswith("100") for account_id in all_ids)


def test_schema_rejects_a_trust_policy_without_a_principal() -> None:
    account = {
        "account_id": "bad",
        "sensitive_resources": ["arn:demo:s3:::bad-finance/*"],
        "principals": [{"id": "role/admin", "type": "role", "attached_policies": [], "trust_policy": "trust-admin"}],
        "policies": [{"id": "trust-admin", "kind": "trust", "owner": "role/admin", "statements": [{"id": "trust", "effect": "Allow", "actions": ["sts:AssumeRole"], "principals": []}]}],
    }
    with pytest.raises(ValueError, match="needs principals"):
        validate_account(account)


def test_generator_refuses_to_reset_the_project_root() -> None:
    with pytest.raises(ValueError, match="project directory itself"):
        generate_dataset(Path("."), n_accounts=90, reset=True)


def test_healthy_policies_are_generated_by_policy_sentry() -> None:
    account = build_account(1, "wildcard_action")
    healthy = [statement for statement in account["policies"][1]["statements"] if "provenance" in statement]
    assert healthy
    assert all(statement["provenance"]["tool"] == "Policy Sentry" for statement in healthy)


def test_mutation_records_are_auditable_and_cover_all_risk_families() -> None:
    combined = build_account(30, "combined", "challenge")
    mutations = combined["mutations"]
    assert {mutation["family"] for mutation in mutations if mutation["kind"] == "risk"} == set(RISK_FAMILIES)
    assert all(mutation["expected_finding"] for mutation in mutations if mutation["kind"] == "risk")
    assert all(not mutation["expected_finding"] for mutation in build_account(31, "none", "challenge")["mutations"])


@pytest.mark.parametrize("template", ["standard", "challenge"])
@pytest.mark.parametrize("scenario", [*RISK_FAMILIES, "combined"])
def test_evidence_labels_match_active_oracle_witness_statements(scenario: str, template: str) -> None:
    account = build_account(42, scenario, template)
    policy_id = account["metadata"]["designated_policy"]
    policy = next(policy for policy in account["policies"] if policy["id"] == policy_id)
    active_ids = {statement["id"] for statement in policy["statements"]}
    evidence_by_family = {
        family: set(statement_ids)
        for family, statement_ids in account["ground_truth"]["family_statement_ids"][policy_id].items()
    }
    witnesses_by_family = {
        finding["family"]: (
            {finding["statement_id"]} | set(finding.get("statement_ids", []))
        ) & active_ids
        for finding in account["labels"]["witnesses"][policy_id]
    }

    assert evidence_by_family == witnesses_by_family
    assert all(statement_ids <= active_ids for statement_ids in map(set, evidence_by_family.values()))


def test_primary_policy_size_is_balanced_across_templates_and_labels() -> None:
    standard = build_account(40, "none", "standard", healthy_profile="s3_read")
    challenge = build_account(40, "none", "challenge", healthy_profile="s3_read")
    standard_statements = len(next(policy for policy in standard["policies"] if policy["id"] == "pol-dev")["statements"])
    challenge_statements = len(next(policy for policy in challenge["policies"] if policy["id"] == "pol-dev")["statements"])
    assert challenge_statements == standard_statements
    for scenario in ("none", *RISK_FAMILIES, "combined"):
        account = build_account(40, scenario, "challenge", healthy_profile="s3_read")
        statements = next(policy for policy in account["policies"] if policy["id"] == "pol-dev")["statements"]
        assert len(statements) == standard_statements


def test_each_risk_family_has_equal_standalone_and_combined_representation() -> None:
    family_prevalence = {
        family: SCENARIO_WEIGHTS[family] + SCENARIO_WEIGHTS["combined"]
        for family in RISK_FAMILIES
    }

    assert len(set(family_prevalence.values())) == 1


def test_policy_sentry_output_is_canonical_for_identical_inputs() -> None:
    resource_a = "arn:aws:s3:::demo-a/*"
    resource_b = "arn:aws:s3:::demo-b/*"
    first = least_privilege_statements("canonical", read=[resource_b, resource_a])
    second = least_privilege_statements("canonical", read=[resource_a, resource_b])
    assert first == second
    assert all(statement["actions"] == sorted(statement["actions"]) for statement in first)
    assert all(statement["resources"] == sorted(statement["resources"]) for statement in first)
