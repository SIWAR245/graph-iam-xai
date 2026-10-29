from baselines import structural_features
from generator import build_account
from graph import FEATURE_DIM, build_graph, set_ablation
from model import HeteroRiskGAT, HeteroRiskGNN, build_model


def test_heterogeneous_graph_and_model_forward_pass() -> None:
    account = build_account(1, "wildcard_action")
    graph = build_graph(account)
    model = HeteroRiskGNN(graph.metadata(), hidden_dim=16)
    logits = model(graph.x_dict, graph.edge_index_dict)
    policies = graph["policy"].x.shape[0]
    assert graph["policy"].x.shape == (policies, FEATURE_DIM)
    assert graph["policy"].risk_mask.sum().item() == sum(policy["kind"] == "identity" for policy in build_account(1, "wildcard_action")["policies"])
    assert graph["policy"].target_mask.sum().item() == 1
    assert logits.shape == (policies, 2)
    expected = set(account["ground_truth"]["statement_ids"][account["metadata"]["designated_policy"]])
    observed = {
        statement_id
        for statement_id, label, eligible in zip(
            graph["statement"].node_ids, graph["statement"].evidence_y, graph["statement"].evidence_mask, strict=True
        )
        if bool(eligible) and bool(label)
    }
    assert observed == expected


def test_heterogeneous_gat_forward_pass() -> None:
    graph = build_graph(build_account(2, "passrole_lambda"))
    model = HeteroRiskGAT(graph.metadata(), hidden_dim=16, heads=2)
    logits = model(graph.x_dict, graph.edge_index_dict)
    assert logits.shape == (graph["policy"].x.shape[0], 2)
    policy_logits, evidence_logits = model.forward_with_evidence(graph.x_dict, graph.edge_index_dict)
    assert policy_logits.shape == logits.shape
    assert evidence_logits.shape == (graph["statement"].x.shape[0],)


def test_conjunctive_families_have_no_single_feature_shortcut() -> None:
    """Experiment 2: healthy accounts also contain each conjunct of the conjunctive risks.

    In Experiment 1 no healthy account ever had a Lambda-scoped PassRole or a trust
    statement naming ``role/dev``, so either flag alone separated the classes.
    """
    safe_account = build_account(3, "none")
    safe_graph = build_graph(safe_account)
    lambda_flag_index = 22
    assert safe_graph["condition"].x[:, lambda_flag_index].sum().item() > 0
    assert FEATURE_DIM == 24
    trusts = safe_graph["statement", "trusts", "principal"].edge_index
    dev_index = safe_graph["principal"].node_ids.index("role/dev")
    assert (trusts[1] == dev_index).any()
    assert structural_features(safe_account, "pol-dev")[-2] > 0


def test_service_principal_is_a_typed_node() -> None:
    graph = build_graph(build_account(3, "none"))
    index = graph["principal"].node_ids.index("service/lambda.amazonaws.com")
    assert graph["principal"].x[index, 23].item() == 1.0


def test_baseline_architectures_forward_pass() -> None:
    graph = build_graph(build_account(5, "combined"))
    for name in ("rgcn", "gcn", "sage", "gat"):
        model = build_model(name, graph.metadata(), hidden_dim=16)
        policy_logits, evidence_logits = model.forward_with_evidence(graph.x_dict, graph.edge_index_dict)
        assert policy_logits.shape == (graph["policy"].x.shape[0], 2)
        assert evidence_logits.shape == (graph["statement"].x.shape[0],)


def test_representation_ablations() -> None:
    account = build_account(5, "combined")
    try:
        set_ablation("no_structural_features")
        graph = build_graph(account)
        assert graph["statement"].x[:, 6:].abs().sum().item() == 0
        set_ablation("no_semantic_links")
        graph = build_graph(account)
        assert graph["statement", "assumes", "principal"].edge_index.shape[1] == 0
        assert graph["statement", "passes", "principal"].edge_index.shape[1] == 0
    finally:
        set_ablation("none")
    assert build_graph(account)["statement", "assumes", "principal"].edge_index.shape[1] > 0


def test_policy_only_baselines() -> None:
    """DeepSets sees one policy; the subgraph ablation drops every cross-policy link."""
    account = build_account(5, "combined")
    graph = build_graph(account)
    model = build_model("deepsets", graph.metadata(), hidden_dim=16)
    policy_logits, evidence_logits = model.forward_with_evidence(graph.x_dict, graph.edge_index_dict)
    assert policy_logits.shape == (graph["policy"].x.shape[0], 2)
    assert evidence_logits.shape == (graph["statement"].x.shape[0],)
    try:
        set_ablation("designated_policy_only")
        sub = build_graph(account)
        assert sub["principal", "attached", "policy"].edge_index.shape[1] == 0
        assert sub["statement", "trusts", "principal"].edge_index.shape[1] == 0
        designated = sub["policy"].policy_ids.index("pol-dev")
        assert set(sub["policy", "contains", "statement"].edge_index[0].tolist()) == {designated}
    finally:
        set_ablation("none")


def test_designated_policy_is_locally_indistinguishable_across_scenarios() -> None:
    """Every risky statement replaces a benign twin with the same local description.

    The multiset of (statement flags, action flags, resource flags, condition
    flags) of the designated policy is identical in all seven scenarios, so a
    model that sees statements without their relations cannot beat chance.
    """
    from generator import SCENARIOS

    def local_multiset(account):
        graph = build_graph(account)
        x = graph.x_dict
        policy = graph["policy"].policy_ids.index("pol-dev")
        contains = graph["policy", "contains", "statement"].edge_index
        rows = []
        for statement in contains[1][contains[0] == policy].tolist():
            row = [tuple(x["statement"][statement].tolist())]
            for relation, node_type in (
                (("statement", "uses_action", "action"), "action"),
                (("statement", "targets", "resource"), "resource"),
                (("statement", "requires", "condition"), "condition"),
            ):
                edges = graph[relation].edge_index
                row.append(tuple(sorted(tuple(x[node_type][t].tolist()) for t in edges[1][edges[0] == statement].tolist())))
            rows.append(tuple(row))
        return sorted(rows)

    # Experiment 3: label-independent structure is drawn at random per account.  With
    # the same draw, every risky policy is locally identical to the healthy
    # one; the extra Experiment 3 twins (trust without identity, invoke scoped to an
    # existing function) only add *exonerating* variants to healthy accounts.
    import generator

    original = generator._structure_choices

    def fixed(index, scenario, template):
        choices = original(index, "combined", template)
        choices.update(trust_only_twin=False, invoke_twin=False)
        return choices

    generator._structure_choices = fixed
    try:
        for template in ("standard", "challenge"):
            healthy = local_multiset(build_account(11, "none", template))
            for scenario in SCENARIOS:
                assert local_multiset(build_account(11, scenario, template)) == healthy
    finally:
        generator._structure_choices = original
