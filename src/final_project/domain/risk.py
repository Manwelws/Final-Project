"""Operational churn risk tiers."""

HIGH_RISK_THRESHOLD = 0.50


def classify_risk(probability: float, decision_threshold: float) -> str:
    """Assign an operational tier from the churn probability and decision threshold."""
    if probability >= HIGH_RISK_THRESHOLD:
        return "High"
    if probability >= decision_threshold:
        return "Medium"
    return "Low"
