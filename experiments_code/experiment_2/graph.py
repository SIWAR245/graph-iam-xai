"""Build heterogeneous policy graphs without baking oracle labels into features."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch_geometric.data import HeteroData

from config import FAMILY_TO_INDEX
from semantics import is_broad_action_pattern, is_broad_resource_pattern


NODE_TYPES = ("principal", "policy", "statement", "action", "resource", "condition")
RELATIONS = (
    ("principal", "attached", "policy"),
    ("policy", "attached_by", "principal"),
    ("principal", "has_trust_policy", "policy"),
    ("policy", "trusts_role", "principal"),
    ("policy", "contains", "statement"),
    ("statement", "in_policy", "policy"),
    ("statement", "uses_action", "action"),
    ("action", "used_by", "statement"),
    ("statement", "targets", "resource"),
    ("resource", "targeted_by", "statement"),
    ("statement", "trusts", "principal"),
    ("principal", "trusted_by", "statement"),
    ("statement", "requires", "condition"),
    ("condition", "required_by", "statement"),
    ("resource", "identifies", "principal"),
    ("principal", "identified_by", "resource"),
    ("statement", "assumes", "principal"),
    ("principal", "assumed_by", "statement"),
    ("statement", "passes", "principal"),
    ("principal", "passed_by", "statement"),
)
FEATURE_DIM = 24
STRUCTURAL_FEATURE_START = len(NODE_TYPES)
SEMANTIC_LINK_RELATIONS = (
    ("resource", "identifies", "principal"),
    ("principal", "identified_by", "resource"),
    ("statement", "assumes", "principal"),
    ("principal", "assumed_by", "statement"),
    ("statement", "passes", "principal"),
    ("principal", "passed_by", "statement"),
)
ABLATIONS = ("none", "no_structural_features", "no_semantic_links", "designated_policy_only")
_ACTIVE_ABLATION = "none"


def set_ablation(name: str | None) -> None:
    """Select a representation ablation for every subsequently built graph.

    ``no_structural_features`` keeps only the node-type one-hot (every
    syntactic flag is zeroed); ``no_semantic_links`` removes the role-ARN
    links and the explicit ``assumes``/``passes`` edges;
    ``designated_policy_only`` keeps only the designated policy, its
    statements and their actions, resources and conditions (no principal,
    no trust policy, no other policy), so the model sees the policy in
    isolation.  The ablation is
    stored in checkpoints so that explanation and evaluation rebuild the
    graphs exactly as during training.
    """
    global _ACTIVE_ABLATION
    name = name or "none"
    if name not in ABLATIONS:
        raise ValueError(f"Unknown ablation {name!r}; choose from {ABLATIONS}")
    _ACTIVE_ABLATION = name


def active_ablation() -> str:
    return _ACTIVE_ABLATION


def _feature(node_type: str, **flags: bool) -> list[float]:
    values = [0.0] * FEATURE_DIM
    values[NODE_TYPES.index(node_type)] = 1.0
    for index, name in (
        (6, "is_trust_policy"),
        (7, "is_allow"),
        (8, "is_deny"),
        (9, "wildcard_action"),
        (10, "wildcard_resource"),
        (11, "has_condition"),
        (12, "principal_is_role"),
        (13, "condition_mfa"),
        (14, "condition_source_ip"),
        (15, "condition_principal_org"),
        (16, "condition_passed_to_service"),
        (17, "resource_is_sensitive"),
        (18, "resource_is_role"),
        (19, "action_is_assume_role"),
        (20, "action_is_passrole"),
        (21, "action_is_lambda_create"),
        (22, "condition_passed_to_service_is_lambda"),
        (23, "principal_is_service"),
    ):
        values[index] = float(flags.get(name, False))
    return values


def identity_policy_ids(account: dict[str, Any]) -> list[str]:
    return [policy["id"] for policy in account["policies"] if policy["kind"] == "identity"]


def build_graph(account: dict[str, Any]) -> HeteroData:
    """Encode structure and policy syntax; labels remain in ``policy.y`` only."""
    data = HeteroData()
    index: dict[str, dict[str, int]] = {node_type: {} for node_type in NODE_TYPES}
    features: dict[str, list[list[float]]] = {node_type: [] for node_type in NODE_TYPES}
    edges: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    role_arns = {
        f"arn:aws:iam::{account['account_id']}:role/{principal['id'].removeprefix('role/')}": principal["id"]
        for principal in account["principals"]
        if principal["type"] == "role"
    }
    sensitive_resources = set(account["sensitive_resources"])

    def add_node(node_type: str, node_id: str, vector: list[float]) -> int:
        if node_id not in index[node_type]:
            index[node_type][node_id] = len(features[node_type])
            features[node_type].append(vector)
        return index[node_type][node_id]

    def add_edge(relation: tuple[str, str, str], source: int, target: int) -> None:
        edges[relation].append((source, target))

    for principal in account["principals"]:
        add_node(
            "principal",
            principal["id"],
            _feature("principal", principal_is_role=principal["type"] == "role", principal_is_service=principal["type"] == "service"),
        )
    for policy in account["policies"]:
        policy_index = add_node("policy", policy["id"], _feature("policy", is_trust_policy=policy["kind"] == "trust"))
        if policy["kind"] == "trust":
            owner_index = index["principal"][policy["owner"]]
            add_edge(("principal", "has_trust_policy", "policy"), owner_index, policy_index)
            add_edge(("policy", "trusts_role", "principal"), policy_index, owner_index)

    for principal in account["principals"]:
        principal_index = index["principal"][principal["id"]]
        for policy_id in principal.get("attached_policies", []):
            policy_index = index["policy"][policy_id]
            add_edge(("principal", "attached", "policy"), principal_index, policy_index)
            add_edge(("policy", "attached_by", "principal"), policy_index, principal_index)

    for policy in account["policies"]:
        policy_index = index["policy"][policy["id"]]
        for statement in policy["statements"]:
            statement_index = add_node(
                "statement",
                statement["id"],
                _feature(
                    "statement",
                    is_allow=statement["effect"] == "Allow",
                    is_deny=statement["effect"] == "Deny",
                    wildcard_action=any(is_broad_action_pattern(action) for action in statement.get("actions", [])),
                    wildcard_resource=any(is_broad_resource_pattern(resource) for resource in statement.get("resources", [])),
                    has_condition=statement.get("condition") is not None,
                ),
            )
            add_edge(("policy", "contains", "statement"), policy_index, statement_index)
            add_edge(("statement", "in_policy", "policy"), statement_index, policy_index)
            for action in statement.get("actions", []):
                action_index = add_node(
                    "action",
                    action,
                    _feature(
                        "action",
                        action_is_assume_role=action == "sts:AssumeRole",
                        action_is_passrole=action == "iam:PassRole",
                        action_is_lambda_create=action == "lambda:CreateFunction",
                    ),
                )
                add_edge(("statement", "uses_action", "action"), statement_index, action_index)
                add_edge(("action", "used_by", "statement"), action_index, statement_index)
            for resource in statement.get("resources", []):
                resource_index = add_node(
                    "resource",
                    resource,
                    _feature(
                        "resource",
                        resource_is_sensitive=resource in sensitive_resources,
                        resource_is_role=resource in role_arns,
                    ),
                )
                add_edge(("statement", "targets", "resource"), statement_index, resource_index)
                add_edge(("resource", "targeted_by", "statement"), resource_index, statement_index)
                if resource in role_arns:
                    role_index = index["principal"][role_arns[resource]]
                    add_edge(("resource", "identifies", "principal"), resource_index, role_index)
                    add_edge(("principal", "identified_by", "resource"), role_index, resource_index)
                    if "sts:AssumeRole" in statement.get("actions", []):
                        add_edge(("statement", "assumes", "principal"), statement_index, role_index)
                        add_edge(("principal", "assumed_by", "statement"), role_index, statement_index)
                    if "iam:PassRole" in statement.get("actions", []):
                        add_edge(("statement", "passes", "principal"), statement_index, role_index)
                        add_edge(("principal", "passed_by", "statement"), role_index, statement_index)
            for trusted_principal in statement.get("principals", []):
                principal_index = index["principal"][trusted_principal]
                add_edge(("statement", "trusts", "principal"), statement_index, principal_index)
                add_edge(("principal", "trusted_by", "statement"), principal_index, statement_index)
            if statement.get("condition") is not None:
                condition_id = ";".join(f"{key}={value}" for key, value in sorted(statement["condition"].items()))
                condition = statement["condition"]
                condition_index = add_node(
                    "condition",
                    condition_id,
                    _feature(
                        "condition",
                        has_condition=True,
                        condition_mfa="mfa" in condition,
                        condition_source_ip="source_ip" in condition,
                        condition_principal_org="principal_org_id" in condition,
                        condition_passed_to_service="passed_to_service" in condition,
                        condition_passed_to_service_is_lambda=condition.get("passed_to_service") == "lambda.amazonaws.com",
                    ),
                )
                add_edge(("statement", "requires", "condition"), statement_index, condition_index)
                add_edge(("condition", "required_by", "statement"), condition_index, statement_index)

    if _ACTIVE_ABLATION == "no_structural_features":
        for node_type in NODE_TYPES:
            for vector in features[node_type]:
                vector[STRUCTURAL_FEATURE_START:] = [0.0] * (FEATURE_DIM - STRUCTURAL_FEATURE_START)
    if _ACTIVE_ABLATION == "no_semantic_links":
        for relation in SEMANTIC_LINK_RELATIONS:
            edges[relation] = []
    if _ACTIVE_ABLATION == "designated_policy_only":
        designated_index = index["policy"][account["metadata"]["designated_policy"]]
        kept_statements = {
            target for source, target in edges[("policy", "contains", "statement")] if source == designated_index
        }
        local = {
            ("policy", "contains", "statement"): lambda s, t: s == designated_index,
            ("statement", "in_policy", "policy"): lambda s, t: t == designated_index,
            ("statement", "uses_action", "action"): lambda s, t: s in kept_statements,
            ("action", "used_by", "statement"): lambda s, t: t in kept_statements,
            ("statement", "targets", "resource"): lambda s, t: s in kept_statements,
            ("resource", "targeted_by", "statement"): lambda s, t: t in kept_statements,
            ("statement", "requires", "condition"): lambda s, t: s in kept_statements,
            ("condition", "required_by", "statement"): lambda s, t: t in kept_statements,
        }
        for relation in RELATIONS:
            keep = local.get(relation)
            edges[relation] = [(s, t) for s, t in edges[relation] if keep and keep(s, t)]
    for node_type in NODE_TYPES:
        data[node_type].x = torch.tensor(features[node_type], dtype=torch.float32).reshape(-1, FEATURE_DIM)
        data[node_type].node_ids = list(index[node_type])
    for relation in RELATIONS:
        relation_edges = edges[relation]
        data[relation].edge_index = torch.tensor(relation_edges, dtype=torch.long).t().contiguous() if relation_edges else torch.empty((2, 0), dtype=torch.long)

    policy_ids = list(index["policy"])
    labels = account["labels"]["policy_family"]
    data["policy"].y = torch.tensor(
        [FAMILY_TO_INDEX[labels[policy_id]] if policy_id in labels else -100 for policy_id in policy_ids], dtype=torch.long
    )
    data["policy"].risk_mask = data["policy"].y >= 0
    data["policy"].policy_ids = policy_ids
    designated_policy = account["metadata"]["designated_policy"]
    data["policy"].target_mask = torch.tensor(
        [policy_id == designated_policy for policy_id in policy_ids], dtype=torch.bool
    )
    # Evidence supervision applies only to statements belonging to the
    # designated policy.  Mutation identifiers are ground truth annotations:
    # they are labels for a second training head, never graph features.
    designated_statement_ids = {
        statement["id"]
        for policy in account["policies"]
        if policy["id"] == designated_policy
        for statement in policy["statements"]
    }
    evidence_statement_ids = set(
        account.get("ground_truth", {}).get("statement_ids", {}).get(designated_policy, [])
    )
    statement_ids = list(index["statement"])
    data["statement"].evidence_mask = torch.tensor(
        [statement_id in designated_statement_ids for statement_id in statement_ids], dtype=torch.bool
    )
    data["statement"].evidence_y = torch.tensor(
        [float(statement_id in evidence_statement_ids) for statement_id in statement_ids], dtype=torch.float32
    )
    data.account_id = account["account_id"]
    return data
