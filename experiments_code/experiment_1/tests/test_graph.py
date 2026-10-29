from generator import build_account
from graph import FEATURE_DIM, build_graph
from model import HeteroRiskGAT, HeteroRiskGNN
from baselines import structural_features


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


def test_graph_distinguishes_lambda_and_ec2_passed_to_service_conditions() -> None:
    risky_graph = build_graph(build_account(2, "passrole_lambda"))
    safe_account = build_account(3, "none")
    safe_graph = build_graph(safe_account)

    lambda_flag_index = 22
    assert risky_graph["condition"].x[:, lambda_flag_index].sum().item() > 0
    assert safe_graph["condition"].x[:, lambda_flag_index].sum().item() == 0
    assert risky_graph["condition"].x.shape[1] == FEATURE_DIM == 23

    risky_baseline = structural_features(build_account(2, "passrole_lambda"), "pol-dev")
    safe_baseline = structural_features(safe_account, "pol-dev")
    assert risky_baseline[-2] > 0
    assert safe_baseline[-2] == 0
    assert risky_baseline[-3] > 0
    assert safe_baseline[-3] > 0
