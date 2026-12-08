"""Operational churn risk tiers and retention playbooks."""

from __future__ import annotations

from dataclasses import dataclass

HIGH_RISK_THRESHOLD = 0.50


@dataclass(frozen=True)
class RiskTierPlaybook:
    """Operational display tokens and retention playbook for a churn risk tier."""

    tier: str
    label: str
    badge_color: str
    hex_color: str
    action_title: str
    action_summary: str


RISK_TIER_PLAYBOOKS: dict[str, RiskTierPlaybook] = {
    "Low": RiskTierPlaybook(
        tier="Low",
        label="Low risk",
        badge_color="green",
        hex_color="#059669",
        action_title="Monitor / Loyalty Track",
        action_summary="No paid intervention required; continue standard loyalty engagement.",
    ),
    "Medium": RiskTierPlaybook(
        tier="Medium",
        label="Medium risk",
        badge_color="orange",
        hex_color="#D97706",
        action_title="Elevated Risk — Automated Outreach",
        action_summary=(
            "Trigger low-touch automated retention campaign "
            "($20 soft offer / self-serve upgrade nudge)."
        ),
    ),
    "High": RiskTierPlaybook(
        tier="High",
        label="High risk",
        badge_color="red",
        hex_color="#E11D48",
        action_title="High-Touch Specialist Save",
        action_summary=(
            "Escalate to retention specialist call with targeted "
            "contract or service-bundle save offer."
        ),
    ),
}


def get_risk_playbook(tier: str) -> RiskTierPlaybook:
    """Return the operational playbook for a known risk tier."""
    try:
        return RISK_TIER_PLAYBOOKS[tier]
    except KeyError as exc:
        raise ValueError(f"Unknown risk tier: {tier!r}") from exc


def classify_risk(
    probability: float,
    decision_threshold: float,
    *,
    high_risk_threshold: float = HIGH_RISK_THRESHOLD,
    clamp_high_to_decision_threshold: bool = True,
) -> str:
    """Assign an operational tier from the churn probability and decision threshold.

    Args:
        probability: Predicted churn probability in ``[0, 1]``.
        decision_threshold: Cost-optimal cutoff used for outreach.
        high_risk_threshold: Probability at which a customer is labelled ``"High"``.
            Defaults to :data:`HIGH_RISK_THRESHOLD` (``0.50``).
        clamp_high_to_decision_threshold: When ``True`` (the default), the effective
            high-risk boundary becomes ``max(high_risk_threshold, decision_threshold)``
            so a customer below the outreach cutoff can never be labelled ``"High"``.
            Pass ``False`` to restore the original legacy band behaviour.

    Returns:
        ``"High"``, ``"Medium"``, or ``"Low"``.
    """
    prob = float(probability)
    cutoff = float(decision_threshold)
    effective_high = float(high_risk_threshold)
    if clamp_high_to_decision_threshold:
        effective_high = max(effective_high, cutoff)

    if prob >= effective_high:
        return "High"
    if prob >= cutoff:
        return "Medium"
    return "Low"
