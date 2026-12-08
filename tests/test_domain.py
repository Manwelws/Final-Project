import numpy as np
import pytest

from final_project.domain import (
    CostMatrix,
    DriftPolicy,
    RetentionConfig,
    RetentionDecision,
    RetentionPolicy,
    RISK_TIER_PLAYBOOKS,
    RetrainingPolicy,
    RiskTierPlaybook,
    get_risk_playbook,
)
from final_project.domain.risk import HIGH_RISK_THRESHOLD, classify_risk
from final_project.evaluation import optimize_threshold


def test_cost_matrix_defaults_and_loss_calculation():
    matrix = CostMatrix()
    assert matrix.cost_fn == 200.0
    assert matrix.cost_fp == 20.0

    # 3 false negatives ($200 each = $600) + 5 false positives ($20 each = $100) -> $700
    loss = matrix.compute_loss(fn=3, fp=5)
    assert loss == 700.0
    assert matrix.total_cost(fn=3, fp=5) == 700.0


def test_cost_matrix_financial_savings_and_roi():
    matrix = CostMatrix()
    default_loss = 36740.0
    optimal_loss = 14880.0

    savings = matrix.compute_net_savings(default_loss, optimal_loss)
    assert savings == 21860.0

    pct = matrix.compute_loss_reduction_pct(default_loss, optimal_loss)
    assert round(pct, 1) == 59.5

    # Zero or negative default loss boundary
    assert matrix.compute_loss_reduction_pct(0.0, 100.0) == 0.0

    # Campaign ROI
    roi = matrix.compute_campaign_roi(gross_revenue_saved=400000.0, campaign_cost=20000.0)
    assert roi == 20.0
    assert matrix.compute_campaign_roi(100.0, 0.0) == 0.0


def test_drift_policy_classification():
    policy = DriftPolicy()
    assert policy.classify_psi(0.04) == "Stable"
    assert policy.classify_psi(0.15) == "Moderate Shift"
    assert policy.classify_psi(0.35) == "Significant Shift (Drift Detected)"

    assert policy.is_drift_detected(0.15) is False
    assert policy.is_drift_detected(0.25) is True
    assert policy.is_drift_detected(0.40) is True


def test_retraining_policy_defaults():
    policy = RetrainingPolicy()
    assert policy.auc_drop_threshold == 0.05
    assert policy.min_labels_for_retrain == 200
    assert policy.recent_window_weeks == 2
    assert policy.sample_decay_rate == 0.85


def test_retraining_policy_decision_rules():
    policy = RetrainingPolicy(auc_drop_threshold=0.05, min_labels_for_retrain=200)

    # 1. Uninitialized model -> initial training
    trigger, reason = policy.should_retrain(recent_auc=0.85, best_recent_auc=None, model_exists=False)
    assert trigger is True
    assert reason == "initial training"

    # 2. Insufficient labels -> do not retrain
    trigger, reason = policy.should_retrain(
        recent_auc=0.75, best_recent_auc=0.88, model_exists=True, n_labeled=150
    )
    assert trigger is False
    assert "insufficient labeled samples" in reason

    # 3. Stable performance within threshold (0.88 - 0.03 = 0.85 >= 0.83)
    trigger, reason = policy.should_retrain(
        recent_auc=0.85, best_recent_auc=0.88, model_exists=True, n_labeled=300
    )
    assert trigger is False
    assert reason == "monitoring"

    # 4. Decayed performance (0.88 - 0.06 = 0.82 < 0.83) -> trigger
    trigger, reason = policy.should_retrain(
        recent_auc=0.82, best_recent_auc=0.88, model_exists=True, n_labeled=300
    )
    assert trigger is True
    assert "performance decay" in reason


def test_retraining_policy_sample_weights():
    policy = RetrainingPolicy(sample_decay_rate=0.85)

    current_week = 5
    available_weeks = [5, 4, 3, 2, 1]
    weights = policy.compute_sample_weights(current_week, available_weeks)

    assert len(weights) == 5
    # Week 5: age 0 -> 0.85^0 = 1.0
    assert weights[0] == 1.0
    # Week 4: age 1 -> 0.85^1 = 0.85
    assert round(weights[1], 4) == 0.85
    # Week 3: age 2 -> 0.85^2 = 0.7225
    assert round(weights[2], 4) == 0.7225


def test_extended_cost_matrix_defaults_preserve_legacy_loss_behaviour():
    matrix = CostMatrix()

    assert matrix.cost_fn == 200.0
    assert matrix.cost_fp == 20.0
    assert matrix.cost_tp == 0.0
    assert matrix.cost_tn == 0.0
    assert matrix.offer_cost == 20.0
    assert matrix.saved_value == 200.0
    assert matrix.compute_loss(fn=3, fp=5) == 700.0
    assert matrix.total_cost(fn=3, fp=5) == 700.0


def test_extended_cost_matrix_validate_costs_accepts_valid_configuration():
    CostMatrix(
        cost_fn=200.0,
        cost_fp=20.0,
        cost_tp=0.0,
        cost_tn=0.0,
        retention_offer_cost=25.0,
        saved_customer_value=300.0,
    ).validate_costs()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cost_fn": -1.0},
        {"cost_fp": -0.01},
        {"cost_tp": -5.0},
        {"cost_tn": -1.0},
        {"retention_offer_cost": -20.0},
        {"saved_customer_value": -200.0},
        {"cost_fn": float("nan")},
        {"saved_customer_value": float("inf")},
    ],
)
def test_extended_cost_matrix_validate_costs_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        CostMatrix(**kwargs).validate_costs()


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan"), float("inf")])
def test_extended_cost_matrix_expected_cost_rejects_invalid_probability(probability):
    with pytest.raises(ValueError):
        CostMatrix().expected_cost(probability)


def test_extended_cost_matrix_expected_cost_and_benefit_defaults():
    matrix = CostMatrix()

    assert matrix.expected_cost(0.0, intervene=True) == 20.0
    assert matrix.expected_cost(0.5, intervene=True) == -80.0
    assert matrix.expected_cost(1.0, intervene=True) == -180.0
    assert matrix.expected_cost(0.9, intervene=False) == 0.0

    assert matrix.expected_benefit(0.10) == pytest.approx(0.0)
    assert matrix.expected_benefit(0.20) == pytest.approx(20.0)
    assert matrix.expected_benefit(0.0) == pytest.approx(-20.0)


def test_extended_cost_matrix_expected_cost_respects_threshold_and_custom_values():
    matrix = CostMatrix(retention_offer_cost=30.0, saved_customer_value=300.0)

    assert matrix.expected_cost(0.05, threshold=0.10) == 0.0
    assert matrix.expected_cost(0.10, threshold=0.10) == 0.0
    assert matrix.expected_cost(0.20, threshold=0.10) == -30.0
    assert matrix.expected_benefit(0.20) == 30.0


def test_extended_cost_matrix_expected_loss_uses_tp_and_tn_costs():
    matrix = CostMatrix(cost_fn=200.0, cost_fp=20.0, cost_tp=5.0, cost_tn=1.0)

    assert matrix.expected_loss(0.25, intervene=False) == pytest.approx(50.75)
    assert matrix.expected_loss(0.25, intervene=True) == pytest.approx(16.25)


def test_extended_cost_matrix_cost_optimal_threshold_delegates_to_evaluation():
    matrix = CostMatrix(cost_fn=50.0, cost_fp=5.0)
    y_true = np.array([0, 0, 1, 1])
    y_probs = np.array([0.1, 0.4, 0.6, 0.9])

    expected = optimize_threshold(
        y_true=y_true,
        y_probs=y_probs,
        cost_matrix=matrix,
    ).cost_optimal_threshold

    assert matrix.cost_optimal_threshold(y_true, y_probs) == expected


def test_retention_config_defaults_and_validation():
    config = RetentionConfig()

    assert config.decision_threshold == 0.10
    assert config.cost_matrix == CostMatrix()
    assert config.budget is None

    with pytest.raises(ValueError):
        RetentionConfig(decision_threshold=1.01)
    with pytest.raises(ValueError):
        RetentionConfig(budget=-1)
    with pytest.raises(ValueError):
        RetentionConfig(cost_matrix=CostMatrix(cost_fn=-1.0))


def test_retention_threshold_decision_boundary_and_tiers():
    policy = RetentionPolicy()

    below = policy.threshold_decision("c1", 0.09)
    at = policy.threshold_decision("c2", 0.10)
    above = policy.threshold_decision("c3", 0.55)

    assert isinstance(below, RetentionDecision)
    assert below.action == "monitor"
    assert below.risk_category == "Low"
    assert below.expected_cost == 0.0
    assert below.expected_benefit == 0.0

    assert at.action == "offer_retention"
    assert at.risk_category == "Medium"
    assert at.expected_cost == pytest.approx(0.0)
    assert at.expected_benefit == pytest.approx(0.0)
    assert "decision threshold" in at.reason

    assert above.action == "offer_retention"
    assert above.risk_category == "High"


def test_retention_tiers_respect_high_decision_cutoff():
    policy = RetentionPolicy(RetentionConfig(decision_threshold=0.60))

    below = policy.threshold_decision("below", 0.55)
    at = policy.threshold_decision("at", 0.60)

    assert below.action == "monitor"
    assert below.risk_category == "Low"
    assert at.action == "offer_retention"
    assert at.risk_category == "High"


def test_retention_cost_optimal_decision_matches_break_even():
    policy = RetentionPolicy()

    below = policy.cost_optimal_decision("low", 0.09)
    break_even = policy.cost_optimal_decision("even", 0.10)
    above = policy.cost_optimal_decision("high", 0.30)

    assert below.action == "monitor"
    assert break_even.action == "offer_retention"
    assert above.action == "offer_retention"
    assert above.expected_benefit == pytest.approx(40.0)
    assert above.expected_cost == pytest.approx(-40.0)
    assert "expected benefit" in above.reason


def test_retention_cost_optimal_decision_with_custom_economics():
    policy = RetentionPolicy(
        RetentionConfig(cost_matrix=CostMatrix(retention_offer_cost=30.0, saved_customer_value=300.0))
    )

    assert policy.cost_optimal_decision("a", 0.09).action == "monitor"
    assert policy.cost_optimal_decision("b", 0.10).action == "offer_retention"
    assert policy.cost_optimal_decision("c", 0.20).action == "offer_retention"


def test_retention_budget_constrained_ranks_by_benefit_and_preserves_order():
    policy = RetentionPolicy(RetentionConfig(budget=2))
    scores = [("a", 0.30), ("b", 0.05), ("c", 0.50), ("d", 0.20)]

    decisions = policy.budget_constrained_decisions(scores)

    assert [decision.customer_id for decision in decisions] == ["a", "b", "c", "d"]
    assert [decision.action for decision in decisions] == [
        "offer_retention",
        "monitor",
        "offer_retention",
        "monitor",
    ]
    assert decisions[2].expected_benefit == pytest.approx(80.0)
    assert "rank 1" in decisions[2].reason
    assert "rank 2" in decisions[0].reason


def test_retention_budget_constrained_accepts_mapping_scores_and_tie_breaks():
    policy = RetentionPolicy(RetentionConfig(budget=1))
    scores = [
        {"CustomerID": "z", "churn_probability": 0.40},
        {"customer_id": "a", "probability": 0.40},
    ]

    decisions = policy.budget_constrained_decisions(scores)

    assert [decision.customer_id for decision in decisions] == ["z", "a"]
    assert [decision.action for decision in decisions] == ["monitor", "offer_retention"]


def test_retention_budget_constrained_rejects_missing_budget_and_bad_inputs():
    with pytest.raises(ValueError, match="budget must be configured"):
        RetentionPolicy().budget_constrained_decisions([("a", 0.5)])

    policy = RetentionPolicy(RetentionConfig(budget=2))
    with pytest.raises(ValueError):
        policy.threshold_decision("bad", 1.5)
    with pytest.raises(TypeError):
        policy.budget_constrained_decisions([("a", 0.5, "extra")])
    with pytest.raises(ValueError):
        policy.budget_constrained_decisions([{"customer_id": "missing-prob"}])


def test_classify_risk_default_bands_follow_production_cutoff():
    assert HIGH_RISK_THRESHOLD == 0.50
    assert classify_risk(0.05, 0.10) == "Low"
    assert classify_risk(0.10, 0.10) == "Medium"
    assert classify_risk(0.49, 0.10) == "Medium"
    assert classify_risk(0.50, 0.10) == "High"
    assert classify_risk(0.90, 0.10) == "High"


def test_classify_risk_legacy_bands_are_available_as_opt_out():
    assert classify_risk(0.55, 0.60, clamp_high_to_decision_threshold=False) == "High"
    assert classify_risk(0.55, 0.70, clamp_high_to_decision_threshold=False) == "High"


def test_classify_risk_never_marks_below_threshold_as_high():
    # By default, thresholds above 0.50 no longer produce a High tier for customers
    # who are below the outreach cutoff.
    assert classify_risk(0.50, 0.60) == "Low"
    assert classify_risk(0.55, 0.60) == "Low"
    assert classify_risk(0.60, 0.60) == "High"
    assert classify_risk(0.75, 0.60) == "High"
    # A 0.60 cutoff leaves no Medium band, which is expected for a high cutoff.
    assert classify_risk(0.59, 0.60) == "Low"


def test_classify_risk_accepts_explicit_high_risk_cutoff():
    assert classify_risk(0.29, 0.10, high_risk_threshold=0.30) == "Medium"
    assert classify_risk(0.30, 0.10, high_risk_threshold=0.30) == "High"
    # The decision threshold still wins when it is stricter than the high cutoff.
    assert (
        classify_risk(
            0.25,
            0.60,
            high_risk_threshold=0.30,
            clamp_high_to_decision_threshold=True,
        )
        == "Low"
    )


def test_risk_tier_classification_and_playbooks():
    assert HIGH_RISK_THRESHOLD == 0.50
    assert classify_risk(0.05, 0.12) == "Low"
    assert classify_risk(0.12, 0.12) == "Medium"
    assert classify_risk(0.49, 0.12) == "Medium"
    assert classify_risk(0.50, 0.12) == "High"

    assert set(RISK_TIER_PLAYBOOKS.keys()) == {"Low", "Medium", "High"}

    low = get_risk_playbook("Low")
    med = get_risk_playbook("Medium")
    high = get_risk_playbook("High")

    assert isinstance(low, RiskTierPlaybook)
    assert low.label == "Low risk"
    assert low.badge_color == "green"
    assert low.hex_color == "#059669"
    assert low.action_title == "Monitor / Loyalty Track"
    assert low.action_summary == "No paid intervention required; continue standard loyalty engagement."

    assert med.label == "Medium risk"
    assert med.badge_color == "orange"
    assert med.badge_color != "red"
    assert med.hex_color == "#D97706"
    assert med.action_title == "Elevated Risk — Automated Outreach"
    assert (
        med.action_summary
        == "Trigger low-touch automated retention campaign ($20 soft offer / self-serve upgrade nudge)."
    )

    assert high.label == "High risk"
    assert high.badge_color == "red"
    assert high.hex_color == "#E11D48"
    assert high.action_title == "High-Touch Specialist Save"
    assert (
        high.action_summary
        == "Escalate to retention specialist call with targeted contract or service-bundle save offer."
    )

    with pytest.raises(ValueError, match="Unknown risk tier"):
        get_risk_playbook("Critical")
