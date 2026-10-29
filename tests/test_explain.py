from explain import explain_policy, xai_metrics
from generator import build_account
from graph import build_graph
from model import HeteroRiskGNN


def test_supervised_explanation_selects_by_threshold_and_emits_counterfactuals() -> None:
    account = build_account(9, "wildcard_action")
    graph = build_graph(account)
    model = HeteroRiskGNN(graph.metadata(), hidden_dim=16)
    model.eval()
    policy_id = account["metadata"]["designated_policy"]

    # The thresholds intentionally force an explanation from a randomly
    # initialised model. This exercises selection and counterfactual wiring,
    # not predictive quality (which is tested through training experiments).
    result = explain_policy(model, -1.0, 0.0, account, policy_id)

    candidate_ids = {
        statement["id"] for policy in account["policies"] if policy["id"] == policy_id for statement in policy["statements"]
    }
    expected = set(account["ground_truth"]["statement_ids"][policy_id])
    assert result["model_alert"]
    assert set(result["explanation_statement_ids"]) == candidate_ids
    assert set(result["ground_truth_statement_ids"]) == expected
    assert result["counterfactual_validation"] is not None
    metrics = xai_metrics([result])
    assert metrics["risk_policies"] == 1
    assert metrics["counterfactual_faithfulness"]["evaluated_risk_explanations"] == 1


def test_xai_metrics_disaggregate_family_and_combined_counterfactuals() -> None:
    def record(families: list[str], predicted: list[str], expected: list[str], drop: float) -> dict:
        return {
            "oracle_families": families,
            "ground_truth_statement_ids": expected,
            "explanation_statement_ids": predicted,
            "model_alert": True,
            "counterfactual_validation": {
                "faithfulness_probability_drop": drop,
                "probability_with_only_selected": 0.9,
                "selected_statement_fraction": 0.1,
            },
        }

    metrics = xai_metrics(
        [
            record(["wildcard_action"], ["a"], ["a"], 0.8),
            record(["cross_assume"], ["b"], ["b"], 0.0),
            record(["wildcard_action", "cross_assume"], ["a"], ["a", "b"], 0.0),
            {"oracle_families": [], "ground_truth_statement_ids": [], "explanation_statement_ids": [], "model_alert": False, "counterfactual_validation": None},
        ]
    )

    assert metrics["by_family"]["wildcard_action"]["exact_mask_recovery_rate"] == 1.0
    assert metrics["by_family"]["combined"]["complete_evidence_recovery_rate"] == 0.0
    assert metrics["by_family"]["cross_assume"]["counterfactual_faithfulness"]["no_positive_drop_rate"] == 1.0
    assert metrics["by_composition"]["combined"]["counterfactual_faithfulness"]["complete_evidence_only"]["evaluated_explanations"] == 0
