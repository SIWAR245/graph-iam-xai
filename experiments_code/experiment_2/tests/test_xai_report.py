from xai_report import _latex, _risk_row
from sweep import _latex as _sweep_latex


def _metrics() -> dict:
    return {
        "risk_policies": 8,
        "detected_risk_policies": 6,
        "detection_coverage": 0.75,
        "detected_without_selected_evidence": 0,
        "exact_mask_recovery_rate": 0.5,
        "complete_evidence_recovery_rate": 0.625,
        "conditional_on_detected_risks": {"f1": 0.8},
        "end_to_end_with_missed_alerts_as_empty_explanations": {"f1": 0.7},
        "counterfactual_faithfulness": {
            "evaluated_explanations": 4,
            "mean_probability_drop_after_removal": 0.4,
            "mean_probability_with_selected_statements_only": 0.8,
            "mean_selected_statement_fraction": 0.2,
            "no_positive_drop_rate": 0.25,
            "complete_evidence_only": {
                "evaluated_explanations": 2,
                "mean_probability_drop_after_removal": 0.5,
                "no_positive_drop_rate": 0.0,
            },
        },
    }


def test_xai_primary_metric_depends_on_family_type() -> None:
    relational = _risk_row(7, "family", "cross_assume", _metrics())
    combined = _risk_row(7, "family", "combined", _metrics())
    syntax = _risk_row(7, "family", "missing_condition", _metrics())
    syntax_without_counterfactual = _metrics()
    syntax_without_counterfactual["counterfactual_faithfulness"]["evaluated_explanations"] = 0
    syntax_without_counterfactual["counterfactual_faithfulness"]["mean_probability_drop_after_removal"] = 0.0
    syntax_without_counterfactual = _risk_row(7, "family", "missing_condition", syntax_without_counterfactual)

    assert relational["primary_xai_metric"] == "exact_mask_recovery_rate"
    assert relational["primary_xai_score"] == 0.5
    assert combined["primary_xai_metric"] == "exact_mask_recovery_rate"
    assert syntax["primary_xai_metric"] == "faithfulness_drop"
    assert syntax["primary_xai_score"] == 0.4
    assert syntax_without_counterfactual["primary_xai_score"] is None


def test_xai_latex_is_ascii_and_escapes_family_names() -> None:
    rendered = _latex(
        [
            {
                "scope": "family",
                "group": "wildcard_action",
                "primary_xai_metric": "faithfulness_drop",
                "primary_xai_score_mean": 0.4,
                "primary_xai_score_std": 0.1,
                "detection_coverage_mean": 0.8,
                "detection_coverage_std": 0.0,
                "xai_f1_end_to_end_mean": 0.7,
                "xai_f1_end_to_end_std": 0.0,
                "exact_mask_recovery_rate_mean": 0.5,
                "exact_mask_recovery_rate_std": 0.1,
                "faithfulness_drop_mean": 0.4,
                "faithfulness_drop_std": 0.1,
                "complete_evidence_faithfulness_drop_mean": 0.5,
                "complete_evidence_faithfulness_drop_std": 0.1,
            }
        ]
    )

    assert rendered.isascii()
    assert r"wildcard\_action" in rendered
    assert "Primary metric" in rendered


def test_sweep_latex_is_ascii_and_escapes_identifiers() -> None:
    rendered = _sweep_latex(
        [
            {
                "model": "structural_logistic_regression",
                "split": "test_ood",
                "runs": 1,
                "f1_mean": 0.5,
                "f1_std": 0.0,
            }
        ]
    )

    assert rendered.isascii()
    assert r"structural\_logistic\_regression" in rendered
    assert r"test\_ood" in rendered
